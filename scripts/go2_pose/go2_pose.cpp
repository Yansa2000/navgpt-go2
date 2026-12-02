#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/common/dds/dds_factory_model.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <regex>
#include <arpa/inet.h>
#include <time.h>
#include <poll.h>
#include <unistd.h>

namespace {
volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }

double monotonic_seconds() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void number(double value) {
    if (std::isfinite(value)) std::cout << value;
    else std::cout << "null";
}

template <typename T, std::size_t N>
void array(const std::array<T, N>& values) {
    std::cout << '[';
    for (std::size_t i = 0; i < N; ++i) {
        if (i) std::cout << ',';
        number(values[i]);
    }
    std::cout << ']';
}

using State = unitree_go::msg::dds_::SportModeState_;
struct Sample { State state; double received; uint64_t sequence; };
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "Usage: go2_pose <network-interface-or-local-ip> [--peer IPv4] [--watch-stdin]\n"
                     "Read rt/sportmodestate and rt/lowstate (DDS domain 0) and emit JSON lines.\n"
                     "Exit with status 3 after 10 seconds without a sample.\n";
        return 0;
    }
    if (argc < 2) {
        std::cerr << "Usage: go2_pose <network-interface-or-local-ip> [--peer IPv4] [--watch-stdin]\n";
        return 2;
    }
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    std::signal(SIGPIPE, SIG_IGN);
    try {
        bool watch_stdin = false;
        std::string peer;
        for (int index = 2; index < argc; ++index) {
            const std::string option = argv[index];
            if (option == "--watch-stdin") {
                watch_stdin = true;
            } else if (option == "--peer" && index + 1 < argc && peer.empty()) {
                peer = argv[++index];
                in_addr peer_address{};
                if (inet_pton(AF_INET, peer.c_str(), &peer_address) != 1) {
                    throw std::runtime_error("--peer requires an IPv4 address");
                }
            } else {
                throw std::runtime_error("Unknown or incomplete option: " + option);
            }
        }
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<Sample> queue;
        uint64_t sequence = 0, dropped = 0;
        int battery_percent = -1;
        double battery_received = 0;
        const std::string interface = argv[1];
        in_addr address{};
        const bool is_address = inet_pton(AF_INET, argv[1], &address) == 1;
        if (!std::regex_match(interface, std::regex("[a-zA-Z0-9_.:-]+")))
            throw std::runtime_error("Invalid interface name or IPv4 address");
        // Select the exact local address when a NIC has multiple IPv4 addresses.
        std::string config = "<CycloneDDS><Domain Id=\"0\"><General><Interfaces>"
            "<NetworkInterface " + std::string(is_address ? "address" : "name") + "=\"" + interface +
            "\"/></Interfaces></General>";
        if (!peer.empty()) {
            config += "<Discovery><ParticipantIndex>auto</ParticipantIndex>"
                      "<Peers><Peer Address=\"" + peer + "\"/></Peers></Discovery>";
        }
        config += "</Domain></CycloneDDS>";
        unitree::common::DdsFactoryModel factory;
        factory.Init(0, config);
        auto subscriber = factory.CreateTopicChannel<State>("rt/sportmodestate");
        factory.SetReader(subscriber, [&](const void* message) {
            const double received = monotonic_seconds();
            std::lock_guard<std::mutex> lock(mutex);
            // Keep DDS callbacks independent of disk/pipe speed, with bounded memory.
            if (queue.size() == 4096) { queue.pop_front(); ++dropped; }
            queue.push_back({*static_cast<const State*>(message), received, ++sequence});
            ready.notify_one();
        }, 0);
        using LowState = unitree_go::msg::dds_::LowState_;
        auto battery_subscriber = factory.CreateTopicChannel<LowState>("rt/lowstate");
        factory.SetReader(battery_subscriber, [&](const void* message) {
            const auto percent = static_cast<const LowState*>(message)->bms_state().soc();
            if (percent > 100) return;
            std::lock_guard<std::mutex> lock(mutex);
            battery_percent = percent;
            battery_received = monotonic_seconds();
        }, 0);
        std::cerr << "Subscribing only: rt/sportmodestate and rt/lowstate, domain 0, interface " << argv[1] << '\n';
        if (!peer.empty()) {
            std::cerr << "Additional unicast discovery peer: " << peer << '\n';
        }
        std::cout << std::setprecision(17);
        double last_received = monotonic_seconds();
        int result = 0;
        while (running) {
            if (watch_stdin) {
                pollfd input{STDIN_FILENO, POLLIN, 0};
                if (poll(&input, 1, 0) > 0 && (input.revents & (POLLIN | POLLHUP | POLLERR))) break;
            }
            Sample sample;
            uint64_t total_dropped;
            int percent;
            double battery_stamp;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait_for(lock, std::chrono::milliseconds(100), [&] { return !queue.empty(); });
                if (queue.empty()) {
                    if (monotonic_seconds() - last_received >= 10.0) {
                        auto native_reader = subscriber->GetReader()->GetNative();
                        const auto matched = native_reader.subscription_matched_status();
                        std::cerr << "No DDS sample received for 10 seconds; check interface, "
                                     "network reachability and topic publication.\n"
                                  << "Matched publishers: " << matched.current_count()
                                  << "; total matches: " << matched.total_count() << '\n';
                        result = 3;
                        break;
                    }
                    continue;
                }
                sample = queue.front();
                queue.pop_front();
                total_dropped = dropped;
                percent = battery_percent;
                battery_stamp = battery_received;
            }
            last_received = sample.received;
            const auto& s = sample.state;
            std::cout << "{\"protocol\":1,\"sequence\":" << sample.sequence
                      << ",\"pc_receive_monotonic_s\":" << sample.received
                      << ",\"dropped_total\":" << total_dropped
                      << ",\"source_stamp_sec\":" << s.stamp().sec()
                      << ",\"source_stamp_nanosec\":" << s.stamp().nanosec()
                      << ",\"position_m\":";
            array(s.position());
            std::cout << ",\"rpy_rad\":"; array(s.imu_state().rpy());
            std::cout << ",\"quaternion_wxyz\":"; array(s.imu_state().quaternion());
            std::cout << ",\"velocity_raw_mps\":"; array(s.velocity());
            std::cout << ",\"yaw_speed_radps\":"; number(s.yaw_speed());
            if (percent >= 0) {
                std::cout << ",\"battery_percent\":" << percent
                          << ",\"battery_receive_monotonic_s\":" << battery_stamp;
            }
            std::cout << ",\"mode\":" << static_cast<int>(s.mode())
                      << ",\"gait_type\":" << static_cast<int>(s.gait_type())
                      << ",\"error_code\":" << s.error_code() << "}\n" << std::flush;
            if (!std::cout) break;
        }
        // Close on this thread before the callback can release the last reference.
        auto reader = subscriber->GetReader()->GetNative();
        reader.close();
        subscriber.reset();
        auto battery_reader = battery_subscriber->GetReader()->GetNative();
        battery_reader.close();
        battery_subscriber.reset();
        return result;
    } catch (const std::exception& error) {
        std::cerr << "go2_pose: " << error.what() << '\n';
        return 1;
    }
}
