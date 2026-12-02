// Aligned RGB8 and lossless Z16 over stdout. This process only accesses the camera.
#include <librealsense2/rs.hpp>
#include <zlib.h>
#include <arpa/inet.h>
#include <poll.h>
#include <unistd.h>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

double monotonic() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool read_frame_request() {
    char request;
    ssize_t count;
    do {
        count = read(STDIN_FILENO, &request, 1);
    } while (count < 0 && errno == EINTR);
    if (count == 0) return false;
    if (count < 0 || request != 'F')
        throw std::runtime_error("invalid RGB-D frame request");
    return true;
}

int main(int argc, char** argv) {
    try {
        if (argc != 5 && argc != 6) {
            std::cerr << "Usage: go2_camera SERIAL WIDTH HEIGHT FPS [STREAM_FPS]\n";
            return 2;
        }
        const int width = std::stoi(argv[2]), height = std::stoi(argv[3]), fps = std::stoi(argv[4]);
        const bool request_frames = argc == 6;
        const int stream_fps = request_frames ? std::stoi(argv[5]) : fps;
        if (stream_fps < 1 || stream_fps > fps)
            throw std::invalid_argument("STREAM_FPS must be between 1 and FPS");
        using Clock = std::chrono::steady_clock;
        const auto send_interval = std::chrono::ceil<Clock::duration>(
            std::chrono::duration<double>(1. / stream_fps));
        auto next_send = Clock::now();
        bool needs_request = request_frames;
        rs2::config config;
        if (std::string(argv[1]) != "-") config.enable_device(argv[1]);
        config.enable_stream(RS2_STREAM_COLOR, width, height, RS2_FORMAT_RGB8, fps);
        config.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, fps);
        rs2::pipeline pipeline;
        auto profile = pipeline.start(config);
        const float scale = profile.get_device().first<rs2::depth_sensor>().get_depth_scale();
        rs2::align align(RS2_STREAM_COLOR);
        double offset = INFINITY, previous = -1;
        int domain = -1;
        unsigned long sequence = 0;
        double last_valid = monotonic();
        while (std::cout.good()) {
            if (needs_request) {
                // The receiver requests only after consuming the previous packet.
                if (!read_frame_request()) break;
                std::this_thread::sleep_until(next_send);
                // Drop the buffered frameset and wait for a new capture in this slot.
                rs2::frameset buffered;
                pipeline.poll_for_frames(&buffered);
                last_valid = monotonic();
                needs_request = false;
            }
            pollfd input{STDIN_FILENO, POLLIN | POLLHUP, 0};
            if (poll(&input, 1, 0) > 0) break;
            rs2::frameset raw;
            if (!pipeline.try_wait_for_frames(&raw, 1000)) continue;
            const double received = monotonic();
            auto frames = align.process(raw);
            auto color = frames.get_color_frame();
            auto depth = frames.get_depth_frame();
            if (!color || !depth) continue;
            const double stamp = color.get_timestamp() / 1000.;
            const double depth_stamp = depth.get_timestamp() / 1000.;
            const int current_domain = color.get_frame_timestamp_domain();
            if (current_domain != depth.get_frame_timestamp_domain() || std::abs(stamp-depth_stamp) > .03) {
                if (monotonic()-last_valid > 5.)
                    throw std::runtime_error("RGB/depth timestamps differ for over 5 seconds");
                continue;
            }
            last_valid = monotonic();
            if (stamp < previous || (domain != -1 && domain != current_domain))
                throw std::runtime_error("camera source clock reset");
            if (stamp == previous) continue;
            previous = stamp;
            domain = current_domain;
            offset = std::min(offset, received-stamp);
            auto intr = depth.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
            std::vector<unsigned char> pixels(width*height*5);
            for (int row = 0; row < height; ++row) {
                std::memcpy(pixels.data()+row*width*3,
                            static_cast<const unsigned char*>(color.get_data())+row*color.get_stride_in_bytes(), width*3);
                std::memcpy(pixels.data()+width*height*3+row*width*2,
                            static_cast<const unsigned char*>(depth.get_data())+row*depth.get_stride_in_bytes(), width*2);
            }
            std::vector<unsigned char> compressed(compressBound(pixels.size()));
            uLongf size = compressed.size();
            if (compress2(compressed.data(), &size, pixels.data(), pixels.size(), 1) != Z_OK)
                throw std::runtime_error("compression failed");
            std::ostringstream header;
            header << std::setprecision(17)
                   << "{\"protocol\":1,\"sequence\":" << ++sequence
                   << ",\"width\":" << width << ",\"height\":" << height
                   << ",\"sampled_ms\":" << stamp*1000
                   << ",\"sampled_remote\":" << stamp+offset
                   << ",\"depth_remote\":" << depth_stamp+offset
                   << ",\"time_domain\":\"" << current_domain
                   << "\",\"scale\":" << scale << ",\"intrinsics\":{\"fx\":" << intr.fx
                   << ",\"fy\":" << intr.fy << ",\"cx\":" << intr.ppx << ",\"cy\":" << intr.ppy
                   << ",\"distortion_model\":\"distortion." << rs2_distortion_to_string(intr.model)
                   << "\",\"coefficients\":[";
            for (int i = 0; i < 5; ++i) header << (i ? "," : "") << intr.coeffs[i];
            header << "]}}";
            const std::string metadata = header.str();
            uint32_t lengths[] = {htonl(metadata.size()), htonl(size)};
            next_send = Clock::now() + send_interval;
            std::cout.write(reinterpret_cast<const char*>(lengths), sizeof(lengths));
            std::cout.write(metadata.data(), metadata.size());
            std::cout.write(reinterpret_cast<const char*>(compressed.data()), size);
            std::cout.flush();
            needs_request = request_frames;
        }
        pipeline.stop();
    } catch (const std::exception& error) {
        std::cerr << "Go2 camera: " << error.what() << "\n";
        return 1;
    }
}
