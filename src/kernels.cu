#include <vector>
#include <cuda_fp16.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <limits>
#include <cmath>

#include "../tester/utils.h"
#define tileHeight 4

/**
 * @brief Computes the trace of a matrix.
 *
 * The trace of a matrix is defined as the sum of its diagonal elements.
 * This function expects a flattened row-major matrix stored in a
 * std::vector. If the matrix is not square, the trace will sum up
 * elements along the main diagonal up to the smaller of rows or cols.
 *
 * @tparam T The numeric type of matrix elements (e.g., float, int).
 * @param h_input A flattened matrix of size rows * cols.
 * @param rows Number of rows in the matrix.
 * @param cols Number of columns in the matrix.
 * @return The trace (sum of diagonal values) of the matrix.
 */
 template <typename T>
 __global__ void CalcTrace(T* d_arr, T* d_localSum, size_t squareSize, size_t cols){
    __shared__ T s_arr[1024];
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;  //the global idx of a thread
    
    if(blockIdx.x == gridDim.x - 1){   //the last block
      if(idx < squareSize)
        s_arr[threadIdx.x] = d_arr[idx * cols + idx];
      else
        s_arr[threadIdx.x] = 0;
    }
    else{                       //not the last block, so each thread need to fetch a data from d_arr
      s_arr[threadIdx.x] = d_arr[idx * cols + idx];
    }

    __syncthreads();
    if(threadIdx.x == 0){
        for(int i = 1; i < blockDim.x; i++)
            s_arr[0] += s_arr[i];
        d_localSum[blockIdx.x] = s_arr[0];
    }
  }



template <typename T>
T trace(const std::vector<T>& h_input, size_t rows, size_t cols) {
  // TODO: Implement the trace function
  size_t squareSize = std::min(rows, cols);
  //printf("--------- ------------ ------------squareLen %d, rows %d, cols %d\n", int(squareSize), int(rows), int(cols)); 
  if(squareSize <= 0)
    return T(0);

  if(squareSize == 1)
    return h_input[0];

  T* d_input = nullptr;
  cudaMalloc(&d_input, squareSize * cols * sizeof(T));
  cudaMemcpyAsync(d_input, h_input.data(), squareSize * cols * sizeof(T), cudaMemcpyHostToDevice);

  int threadsPerBlk = std::min(1024, (int)squareSize);
  int blksPerGrid = (squareSize - 1) / threadsPerBlk + 1;
  //printf("--------- ------------ ------------threads num %d, block num %d\n", threadsPerBlk, blksPerGrid);
   T* d_localSum = nullptr;   //each thread in a block gets a data from d_input, then sum these data and store the sum in d_localSum.
   cudaMalloc(&d_localSum, blksPerGrid * sizeof(T));
  
  CalcTrace<T><<<blksPerGrid, threadsPerBlk>>>(d_input, d_localSum, squareSize, cols);

  cudaDeviceSynchronize();
  T* h_localSum = new T[blksPerGrid];
  cudaMemcpy(h_localSum, d_localSum, blksPerGrid * sizeof(T), cudaMemcpyDeviceToHost);
 
  T totalSum = T(0);
  for(int i = 0; i < blksPerGrid; i++)
    totalSum += h_localSum[i];
 
  cudaFree(d_input);
  cudaFree(d_localSum);
  delete h_localSum;
  return totalSum;
}




/**
 * @brief Computes flash attention for given query, key, and value tensors.
 * 
 * @tparam T Data type (float) for input/output tensors
 * @param[in] h_q Query tensor of shape [batch_size, tgt_seq_len, query_heads, head_dim]
 * @param[in] h_k Key tensor of shape [batch_size, src_seq_len, kv_heads, head_dim]
 * @param[in] h_v Value tensor of shape [batch_size, src_seq_len, kv_heads, head_dim]
 * @param[out] h_o Output attention tensor of shape [batch_size, tgt_seq_len, query_heads, head_dim]
 * @param[in] batch_size Batch dimension size
 * @param[in] target_seq_len Target sequence length
 * @param[in] src_seq_len Source sequence length  
 * @param[in] query_heads Number of query attention heads
 * @param[in] kv_heads Number of key/value heads (supports grouped query attention)
 * @param[in] head_dim Dimension size of each attention head
 * @param[in] is_causal Whether to apply causal masking
 */

template <typename T>
__device__ __forceinline__ T castFloatToT(float v);

template <>
__device__ __forceinline__ float castFloatToT<float>(float v) { return v; }

template <>
__device__ __forceinline__ half castFloatToT<half>(float v) { return __float2half(v); }

__device__ __forceinline__ float castToFloat(float v) { return v; }

__device__ __forceinline__ float castToFloat(half v) { return __half2float(v); }


template <typename T>
__global__ void flashAttentionKernel(
    T* q, T* k, T* v, T* o, int batch_size,
    int target_seq_len, int src_seq_len, int query_heads, int kv_heads, int head_dim, bool is_causal, bool isHalfType) {

        //uint blockId = blockIdx.z * (gridDim.y*gridDim.x) + blockIdx.y * gridDim.x + blockIdx.x;
        //uint idx = blockId * (blockDim.y*blockDim.x) + threadIdx.y * blockDim.x + threadIdx.x;  //global idx for a thread
        int b_idx = blockIdx.z;
        int qh_head_idx = blockIdx.y;
        int q_row_idx = blockIdx.x * tileHeight + threadIdx.y;          
        
        int kv_head_idx = qh_head_idx * kv_heads / query_heads;
        //int valid_seq_len = is_causal? min(q_row_idx + 1, src_seq_len) : src_seq_len;
        int valid_seq_len = src_seq_len;


        //assume head_dim <= 128
        __shared__ T q_patch[tileHeight][128]; 
        __shared__ T k_patch[tileHeight][128];
        __shared__ float intermediate[tileHeight][2048];
        __shared__ float softmaxSum[tileHeight];
    
        //load Q tile of current block to smem (smem:share memory)  
        if(q_row_idx < target_seq_len && threadIdx.x < head_dim){
            int q_offset = b_idx * (target_seq_len * query_heads * head_dim) + \
                           q_row_idx * (query_heads * head_dim) + qh_head_idx * head_dim + threadIdx.x;
            q_patch[threadIdx.y][threadIdx.x] = q[q_offset];
        }

        //load K to smem tile by tile
        int valid_row_curTile;
        for(int i = 0; i < (valid_seq_len - 1) / tileHeight + 1; i++){
            int k_row_idx = i * tileHeight + threadIdx.y;
 
            //load tile i to smem
            if(k_row_idx < valid_seq_len && threadIdx.x < head_dim){
                int k_offset = ((b_idx * src_seq_len + k_row_idx) * kv_heads + kv_head_idx) * head_dim + threadIdx.x;
                k_patch[threadIdx.y][threadIdx.x] = k[k_offset];
            }
            __syncthreads();

            //dot product: q patch * k patch
            valid_row_curTile = (i == (valid_seq_len - 1) / tileHeight)? valid_seq_len % tileHeight : tileHeight;
            if(valid_row_curTile == 0)
                valid_row_curTile = tileHeight;

            if(q_row_idx < target_seq_len && threadIdx.x < valid_row_curTile){
              if(is_causal && q_row_idx < threadIdx.x + i * tileHeight)
                intermediate[threadIdx.y][threadIdx.x + i * tileHeight] = -INFINITY;
              else{
                float sum = 0.0f;               
                for(int j = 0; j < head_dim; j++)
                      sum += castToFloat(q_patch[threadIdx.y][j]) * castToFloat(k_patch[threadIdx.x][j]);
                   
                intermediate[threadIdx.y][threadIdx.x + i * tileHeight] = sum; 
              }                                             
            }   
        }
        __syncthreads();


        valid_row_curTile = (blockIdx.x == (target_seq_len - 1) / tileHeight)? target_seq_len % tileHeight : tileHeight;
        if(valid_row_curTile == 0)
            valid_row_curTile = tileHeight;

        //find max value
        if(threadIdx.y == 0 && threadIdx.x < valid_row_curTile){
            float maxVal = -INFINITY;          
            for(int i = 0; i < valid_seq_len; i++){
                if(maxVal < intermediate[threadIdx.x][i])
                    maxVal = intermediate[threadIdx.x][i];
            }
            //scale, exp
            float softmax_sum = 0.0f;
            float scale_factor = 1.0f / sqrt(static_cast<float>(head_dim) + 1e-8f);
            for(int i = 0; i < valid_seq_len; i++){
                if(intermediate[threadIdx.x][i] > -INFINITY){
                  intermediate[threadIdx.x][i] = exp((intermediate[threadIdx.x][i] - maxVal) * scale_factor);
                  softmax_sum += intermediate[threadIdx.x][i];
                }
                else{
                  intermediate[threadIdx.x][i] = 0.0f;
                }
  
            }
            softmaxSum[threadIdx.x] = softmax_sum;
        }
        __syncthreads();


        //dot product intermediate with V       
        if(q_row_idx < target_seq_len && threadIdx.x < head_dim){
          float dotProduct = 0.0f;
            for(int i = 0; i < valid_seq_len; i++){
                int v_offset = ((b_idx * src_seq_len + i) * kv_heads + kv_head_idx) * head_dim + threadIdx.x;
                dotProduct += intermediate[threadIdx.y][i] * castToFloat(v[v_offset]);
            }
            //softmax
            if(softmaxSum[threadIdx.y] > 0.0f)
                dotProduct /= (softmaxSum[threadIdx.y] + 1e-12f);
            //store it to o
            int o_offset = b_idx * (target_seq_len * query_heads * head_dim) +  \
                            q_row_idx * (query_heads * head_dim) + qh_head_idx * head_dim + threadIdx.x;
            
            o[o_offset] = castFloatToT<T>(dotProduct);
        }
}



template <typename T>
void flashAttention(const std::vector<T>& h_q, const std::vector<T>& h_k,
                    const std::vector<T>& h_v, std::vector<T>& h_o,
                    int batch_size, int target_seq_len, int src_seq_len, 
                    int query_heads, int kv_heads, int head_dim, bool is_causal) {
                    
    if (query_heads % kv_heads != 0) {
        return;
    }

    T *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    cudaMalloc(&d_q, batch_size * target_seq_len * query_heads * head_dim * sizeof(T));
    cudaMalloc(&d_k, batch_size * src_seq_len * kv_heads * head_dim * sizeof(T));
    cudaMalloc(&d_v, batch_size * src_seq_len * kv_heads * head_dim * sizeof(T));
    cudaMalloc(&d_o, batch_size * target_seq_len * query_heads * head_dim * sizeof(T)); 

    cudaMemcpy(d_q, h_q.data(), batch_size * target_seq_len * query_heads * head_dim * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), batch_size * src_seq_len * kv_heads * head_dim * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), batch_size * src_seq_len * kv_heads * head_dim * sizeof(T), cudaMemcpyHostToDevice);   

    dim3 gridDim((target_seq_len + tileHeight - 1) / tileHeight, query_heads, batch_size);
    dim3 blockDim(max(tileHeight,head_dim), tileHeight);

    bool isHalfType = false;
    if constexpr (std::is_same<T, half>::value){
      isHalfType = true;
    }
    flashAttentionKernel<T><<<gridDim, blockDim>>>(
        d_q, d_k, d_v, d_o,
        batch_size, target_seq_len, src_seq_len,
        query_heads, kv_heads, head_dim,
        is_causal, isHalfType
    );

    cudaDeviceSynchronize();

    cudaMemcpy(h_o.data(), d_o, batch_size * target_seq_len * query_heads * head_dim * sizeof(T), cudaMemcpyDeviceToHost);

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_o);     

}


// *********************************************************************
// Explicit Template Instantiations (REQUIRED FOR LINKING WITH TESTER.O)
// DO NOT MODIFY THIS SECTION
// *********************************************************************
template int trace<int>(const std::vector<int>&, size_t, size_t);
template float trace<float>(const std::vector<float>&, size_t, size_t);
template void flashAttention<float>(const std::vector<float>&, const std::vector<float>&,
  const std::vector<float>&, std::vector<float>&,
  int, int, int, int, int, int, bool);
template void flashAttention<half>(const std::vector<half>&, const std::vector<half>&,
  const std::vector<half>&, std::vector<half>&,
  int, int, int, int, int, int, bool);
