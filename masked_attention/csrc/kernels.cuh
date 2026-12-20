// CUDA kernels for masked multi-head attention: forward, dQ and dK/dV.
// One (batch, head) pair per grid (z, y) index. No N x M score matrix is ever stored.
#pragma once

// rows of keys (queries in dK/dV) staged in shared memory per iteration; override with -DTILE=<n>.
// Static shared memory is 2 * TILE * head_dim * 4 bytes (a little more in dK/dV) and must stay under 48 KiB.
#ifndef TILE
#define TILE 32
#endif

#define LOG2_E 1.4426950408889634f

// for non contiguous memory
struct Strides {
    long long b;
    long long h;
    long long qkv;
    long long hd;
};

struct MaskStrides {
    long long b;
    long long q;
    long long k;
};

template <typename T, int head_dim, int lanes_per_query>
__global__ void attention_forward(
    const T* q,
    const T* k,
    const T* v,
    const bool* mask,
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    MaskStrides m_stride,
    int num_queries,
    int num_keys,
    int num_heads,
    float scale,
    T* out,
    float* lse
) {
    int thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    int row = thread_id/lanes_per_query;
    int lane = thread_id%lanes_per_query;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head

    long long offset = b * num_heads + h;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;

    out+= offset * num_queries * head_dim;
    lse+= offset * num_queries;

    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    // guaranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }

    // query mask calc
    bool valid = row < num_queries;
    if (valid && q_valid) {
        valid = q_valid[row];
    }

    // put into local mem
    float local_q[head_dim];

    if (valid) {
        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {

            // strided
            local_q[i] = static_cast<float>(q[row * q_stride.qkv + i * q_stride.hd]) * scale;
        }
    }

    __shared__ float shared_keys[TILE * head_dim];
    __shared__ float shared_values[TILE * head_dim];

    float acc[head_dim] = {0.f};
    float denom = 0.f;
    float max_score = -INFINITY;

    for (int i = 0; i < num_keys; i+=TILE) {

        // cooperatively load
        int size = min(TILE, num_keys - i) * head_dim;

        // loading
        for (int j = threadIdx.x; j< size; j+= blockDim.x){

            int key_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_keys[j] = static_cast<float>(k[i * k_stride.qkv + key_ind * k_stride.qkv + head_dim_ind * k_stride.hd]);
            shared_values[j] = static_cast<float>(v[i* v_stride.qkv + key_ind * v_stride.qkv + head_dim_ind * v_stride.hd]);
        }
        __syncthreads();

        // Each thread processes keys
        if (valid) {
            // no work if no query
            int keys = size/head_dim;
            for(int j = lane; j< keys; j+= lanes_per_query){
                // skip masked keys
                if(kv_valid && !kv_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)row * m_stride.q + (i + j) * m_stride.k]){
                    continue;
                }

                float score = 0.f;

                for(int k = 0; k<head_dim; k++){
                    score += local_q[k] * shared_keys[j * head_dim + k];
                }

                // refactoring softmax to avoid overflow
                float new_max = fmaxf(max_score, score);

                // correct exp
                float correction = expf(max_score - new_max);
                float weight = expf(score - new_max);
                max_score = new_max;

                // accumulate softmax scores
                denom = denom * correction + weight;

                for(int k = 0; k<head_dim; k++){
                     acc[k] = acc[k] * correction + weight * shared_values[j * head_dim + k];
                }
            }
        }
        __syncthreads();
    }

    // reduce softmax max val across thread lanes for the same query
    float temp_max = max_score;
    for (int i = lanes_per_query/2; i > 0; i/=2){
        max_score = fmaxf(max_score,__shfl_xor_sync(0xffffffff, max_score, i, lanes_per_query));
    }

    // rescaling
    float rescale;
    if (max_score == -INFINITY){
        rescale = 0;
    }
    else{
        rescale = expf(temp_max - max_score);
    }
    denom *= rescale;
    for (int i = 0; i < head_dim; i ++){
        acc[i]  *= rescale;
    }

    // summing denom and acc
    for (int l = lanes_per_query/2; l > 0; l/=2){
        denom += __shfl_down_sync(0xffffffff, denom, l, lanes_per_query);
        for (int j = 0; j < head_dim; j++){
            acc[j] += __shfl_down_sync(0xffffffff, acc[j], l, lanes_per_query);
        }
    }

    // Normalize and write final attention output. only the first lane per query writes output
    if (row < num_queries && lane == 0) {
        for (int i=0; i<head_dim; i++){
            if (denom > 0.f) {
                out[row *head_dim + i] = static_cast<T>(acc[i] /denom);
            }
            else {
                out[row * head_dim+ i] = static_cast<T>(0.f);
            }
        }

        // save log sum exp so backwards doesn't have to calculate denom again
        if (denom > 0.f) {
            lse[row] = (max_score + logf(denom)) * LOG2_E;
        } else {
            lse[row] = -INFINITY;
        }
    }
}

template <typename T, int head_dim, int lanes_per_query>
__global__ void attention_backward_dq(
    const T* q,
    const T* k,
    const T* v,
    const T* dA,
    float* D, // D: (B, H, num_queries)
    const float* lse, // lse: (B, H, num_queries)
    const bool* mask,
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    Strides dA_stride,
    MaskStrides m_stride,
    int num_queries,
    int num_keys,
    int num_heads,
    float scale,
    T* out
){
    int thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    int row = thread_id / lanes_per_query;
    int lane = thread_id % lanes_per_query;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head
    long long offset = b * num_heads + h;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;
    dA += b * dA_stride.b + h * dA_stride.h;

    lse+= offset * num_queries;
    D += offset * num_queries;
    out += offset * num_queries * head_dim;

    // same as forward
    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    // guaranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }

    // query mask calc
    bool valid = row < num_queries;
    if (valid && q_valid) {
        valid = q_valid[row];
    }

    // skip fully masked queries
    if (valid) {
        valid = lse[row] != -INFINITY;
    }

    // put into local mem
    float local_q[head_dim];
    float local_dA[head_dim];
    float local_lse;

    if (valid) {
        // cache locally
        local_lse = lse[row];

        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {
            // strided
            local_q[i] = static_cast<float>(q[row * q_stride.qkv + i * q_stride.hd]) * scale;
            local_dA[i] = static_cast<float>(dA[row * dA_stride.qkv + i * dA_stride.hd]);
        }
    }

    __shared__ float shared_keys[TILE * head_dim];
    __shared__ float shared_values[TILE * head_dim];

    float accPdP[head_dim]= {0.f};
    float accP[head_dim]= {0.f};
    // dq = sum(P * dP * k) - D * sum(P * k), so D is only needed after the loop
    float accD = 0.f;

    for (int i = 0; i < num_keys; i+=TILE) {
        // cooperatively load
        int size = min(TILE, num_keys - i) * head_dim;

        // loading
        for (int j = threadIdx.x; j< size; j+= blockDim.x){
            int key_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_keys[j] = static_cast<float>(k[i * k_stride.qkv + key_ind * k_stride.qkv + head_dim_ind * k_stride.hd]);
            shared_values[j] = static_cast<float>(v[i* v_stride.qkv + key_ind * v_stride.qkv + head_dim_ind * v_stride.hd]);
        }
        __syncthreads();

        // similar to forward
        if (valid) {
            int keys = size / head_dim;
            for(int j = lane; j< keys; j+= lanes_per_query){

                // skip masked keys
                if(kv_valid && !kv_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)row * m_stride.q + (i + j) * m_stride.k]){
                    continue;
                }

                // softmax backward: dS = dL/dS = P * (dP - D), where D = sum over keys of P * dP
                float S = 0.f;
                float dP = 0.f;

                for(int k = 0; k<head_dim; k++){
                    S += local_q[k] * shared_keys[j * head_dim + k];
                    dP += local_dA[k] * shared_values[j * head_dim + k];
                }

                float P = exp2f(S * LOG2_E - local_lse);

                accD += P * dP;
                for(int k = 0; k<head_dim; k++){
                    accPdP[k] += P * dP * shared_keys[j * head_dim + k];
                    accP[k] += P * shared_keys[j * head_dim + k];
                }
            }
        }
        __syncthreads();
    }

    // accumulate across the lanes
    for(int j= lanes_per_query/2; j>=1; j/=2){
        accD+=__shfl_down_sync(0xffffffff, accD, j, lanes_per_query);
        for (int k = 0; k<head_dim; k++){
            accPdP[k]+=__shfl_down_sync(0xffffffff, accPdP[k], j, lanes_per_query);
            accP[k] +=__shfl_down_sync(0xffffffff, accP[k], j, lanes_per_query);
        }
    }

    // add gradients (only first lane needs to write)
    if (row < num_queries && lane == 0) {
        for (int i=0; i<head_dim; i++){
            out[row * head_dim + i] = static_cast<T>((accPdP[i] - accP[i] * accD) * scale);
        }

        // write result to global mem
        D[row] = accD;
    }
}

template <typename T, int head_dim>
__global__ void attention_backward_dkv(
    const T* q,
    const T* k,
    const T* v,
    const T* dA,
    const float* D, // D: (B, H, num_queries)
    const float* lse, // lse: (B, H, num_queries)
    const bool* mask,
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    Strides dA_stride,
    MaskStrides m_stride,
    int num_queries,
    int num_keys,
    int num_heads,
    float scale,
    T* dk,
    T* dv
){
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head
    long long offset = b * num_heads + h;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;
    dA += b * dA_stride.b + h * dA_stride.h;

    lse+= offset * num_queries;
    D += offset * num_queries;
    dk += offset * num_keys * head_dim;
    dv += offset * num_keys * head_dim;

    // same as forward
    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    // guaranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }

    //key mask calc
    bool valid = col < num_keys;

    if(valid && kv_valid){
        valid = kv_valid[col];
    }

    // put into local mem
    float local_k[head_dim];
    float local_v[head_dim];

    if (valid) {
        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {
            // strided
            local_k[i] = static_cast<float>(k[col * k_stride.qkv + i * k_stride.hd]);
            local_v[i] = static_cast<float>(v[col * v_stride.qkv + i * v_stride.hd]);
        }
    }

    __shared__ float shared_q[TILE * head_dim];
    __shared__ float shared_dA[TILE * head_dim];
    __shared__ float shared_lse[TILE];
    __shared__ float shared_D[TILE];

    float acc_dk[head_dim] = {0.f};
    float acc_dv[head_dim] = {0.f};

    for(int i =0 ; i<num_queries; i+=TILE){
        // cooperatively load
        int size = min(TILE, num_queries - i);

        // loading
        for (int j = threadIdx.x; j< size * head_dim; j+= blockDim.x){
            int q_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_q[j] = static_cast<float>(q[i * q_stride.qkv + q_ind * q_stride.qkv + head_dim_ind * q_stride.hd]) * scale;
            shared_dA[j] = static_cast<float>(dA[i* dA_stride.qkv + q_ind * dA_stride.qkv + head_dim_ind * dA_stride.hd]);
        }
        for (int j = threadIdx.x; j<size; j+= blockDim.x){
            shared_lse[j] = static_cast<float>(lse[i+j]);
            shared_D[j] = static_cast<float>(D[i+j]);
        }
        __syncthreads();

        if (valid) {
            int queries = size;
            for(int j = 0; j< queries; j++){
                // skip masked queries
                if(q_valid && !q_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)(i + j) * m_stride.q + col * m_stride.k]){
                    continue;
                }

                // skip fully masked queries
                if(shared_lse[j] == -INFINITY){
                    continue;
                }

                // softmax backward: dS = dL/dS = P * (dP - D), where D = sum over keys of P * dP
                float S = 0.f;
                float dP = 0.f;

                for(int k = 0; k < head_dim; k++){
                    S += local_k[k] * shared_q[j * head_dim + k];
                    dP += local_v[k] * shared_dA[j * head_dim + k];
                }

                float P = exp2f(S * LOG2_E -  shared_lse[j]);
                float dS = P * (dP - shared_D[j]);

                // add to accum
                for(int k = 0; k<head_dim; k++){
                    acc_dk[k] += shared_q[j * head_dim + k] * dS;
                    acc_dv[k] += P * shared_dA[j * head_dim + k];
                }
            }
        }
        __syncthreads();
    }

    if (col < num_keys) {
        for (int i=0; i<head_dim; i++){
            dk[col * head_dim + i] = static_cast<T>(acc_dk[i]);
            dv[col * head_dim + i] = static_cast<T>(acc_dv[i]);
        }
    }
}
