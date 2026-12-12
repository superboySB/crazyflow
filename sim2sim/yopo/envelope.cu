// Additional metric. Test a bounding sphere against occupied voxel boxes in
// the same mirrored native grid without changing the planner or depth image.
#include "sensor_simulator.cuh"
#include <stdexcept>
#include <utility>
#include <vector>

void hashMap(const std::vector<int>&, raycast::Vector3f, raycast::Vector3i);

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

#include "sensor.cu"

using namespace raycast;

__global__ void overlap(GridMap grid, Vector3f pos, float radius, int span, int *hit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int width = 2 * span + 1;
    if (i >= width * width * width) return;

    Vector3i v = grid.Pos2Vox(pos);
    v.x += i % width - span;
    v.y += i / width % width - span;
    v.z += i / (width * width) - span;
    Vector3f c = grid.Vox2Pos(v);
    float half = grid.raycast_step_ * 0.5f;
    float x = fmaxf(fabsf(pos.x - c.x) - half, 0.f);
    float y = fmaxf(fabsf(pos.y - c.y) - half, 0.f);
    float z = fmaxf(fabsf(pos.z - c.z) - half, 0.f);
    if (x*x + y*y + z*z <= radius*radius && grid.mapQuery(c) == 1) atomicExch(hit, 1);
}

bool intersects(GridMap& grid, Vector3f pos, float radius, int *hit) {
    int span = int(ceilf(radius / grid.raycast_step_));
    int width = 2 * span + 1;
    checkCuda(cudaMemset(hit, 0, sizeof(int)));
    overlap<<<(width * width * width + 255) / 256, 256>>>(grid, pos, radius, span, hit);
    int result;
    checkCuda(cudaMemcpy(&result, hit, sizeof(result), cudaMemcpyDeviceToHost));
    return result != 0;
}
