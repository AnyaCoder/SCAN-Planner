#include "voxel_save_buffer.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using Buffer = fast_lio::VoxelSaveBuffer;

std::vector<Buffer::Point> snapshot(const Buffer &buffer)
{
    std::vector<Buffer::Point> result;
    buffer.forEach([&result](const Buffer::Point &point) { result.push_back(point); });
    return result;
}

long residentBytes()
{
    std::ifstream statm("/proc/self/statm");
    long total = 0, resident = 0;
    statm >> total >> resident;
    return resident * sysconf(_SC_PAGESIZE);
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const std::string mode = argv[1];
    Buffer buffer(0.05);
    if (mode == "centroids")
    {
        for (int i = 0; i < 100; ++i)
            buffer.add(0.001f, 0.002f, 0.003f, 1.0f);
        const auto first = snapshot(buffer);
        buffer.add(0.041f, 0.042f, 0.043f, 102.0f);
        buffer.add(-0.001f, 0.002f, 0.003f, 10.0f);
        buffer.add(-0.049f, 0.002f, 0.003f, 20.0f);
        buffer.add(0.051f, 0.002f, 0.003f, 30.0f);
        const auto second = snapshot(buffer);
        buffer.add(0.052f, 0.002f, 0.003f, 40.0f);
        const auto third = snapshot(buffer);
        std::cout << first.size() << ' ' << second.size() << ' ' << third.size() << '\n';
        for (const auto &point : third)
            std::cout << point.x << ' ' << point.y << ' ' << point.z << ' ' << point.intensity << '\n';
    }
    else if (mode == "repeat")
    {
        std::vector<Buffer::Point> frame;
        for (int i = 0; i < 2000; ++i)
            frame.push_back(Buffer::Point{(i % 100) * 0.05f + 0.013f,
                                         (i / 100) * 0.05f + 0.017f, 0.019f, 10.0f});
        const auto addFrame = [&]() {
            for (const auto &point : frame)
                buffer.add(point.x, point.y, point.z, point.intensity);
        };
        for (int i = 0; i < 10; ++i)
            addFrame();
        const auto initial_size = buffer.size();
        const long before = residentBytes();
        // Ten minutes of 10 Hz repeat scans; the old buffer stored 12M points.
        for (int i = 0; i < 6000; ++i)
            addFrame();
        const long after = residentBytes();
        std::cout << initial_size << ' ' << buffer.size() << ' ' << before << ' ' << after << '\n';
    }
    else if (mode == "invalid")
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        buffer.add(nan, 0, 0, 1);
        buffer.add(0, inf, 0, 1);
        buffer.add(0, 0, -inf, 1);
        buffer.add(std::numeric_limits<float>::max(), 0, 0, 1);
        int rejected = 0;
        for (double leaf : {0.0, -0.05, static_cast<double>(nan), static_cast<double>(inf)})
        {
            try { Buffer invalid(leaf); }
            catch (const std::invalid_argument &) { ++rejected; }
        }
        std::cout << buffer.size() << ' ' << rejected << '\n';
    }
    else
        return 2;
}
