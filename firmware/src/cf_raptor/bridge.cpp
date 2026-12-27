// PX4 POSIX SITL only. The peer is the simulator that started this instance.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sys/socket.h>
#include <unistd.h>
#include <matrix/matrix/math.hpp>
#include <px4_platform_common/defines.h>
#include <px4_platform_common/posix.h>
#include <drivers/drv_hrt.h>
#include <uORB/Publication.hpp>
#include <uORB/Subscription.hpp>
#include <uORB/topics/actuator_motors.h>
#include <uORB/topics/raptor_input.h>
#include <uORB/topics/register_ext_component_request.h>
#include <uORB/topics/register_ext_component_reply.h>
#include <uORB/topics/trajectory_setpoint.h>
#include <uORB/topics/vehicle_angular_velocity.h>
#include <uORB/topics/vehicle_attitude.h>
#include <uORB/topics/vehicle_local_position.h>
#include <uORB/topics/vehicle_status.h>

void cf_policy_reset();
int cf_policy_backend();
void cf_policy_step(const float *obs, float *out);

namespace {
struct Request {
    uint32_t sequence;
    enum Opcode : uint32_t { Reset, Direct, Native, Exit, State } opcode;
    float obs[22];
};
struct Reply {
    uint64_t timestamp;
    uint32_t sequence;
    uint32_t backend;
    float action[4];
    float motors[4];
    float history[4];
};
static_assert(sizeof(Request) == 96 && sizeof(Reply) == 64);

class Bridge {
    bool active = false;
    static constexpr uint8_t mode = vehicle_status_s::NAVIGATION_STATE_EXTERNAL1;
    uORB::Publication<register_ext_component_reply_s> registration{ORB_ID(register_ext_component_reply)};
    uORB::Publication<vehicle_status_s> status{ORB_ID(vehicle_status)};
    uORB::Publication<trajectory_setpoint_s> target{ORB_ID(trajectory_setpoint)};
    uORB::Publication<vehicle_attitude_s> attitude{ORB_ID(vehicle_attitude)};
    uORB::Publication<vehicle_local_position_s> position{ORB_ID(vehicle_local_position)};
    uORB::Publication<vehicle_angular_velocity_s> gyro{ORB_ID(vehicle_angular_velocity)};
    uORB::Publication<actuator_motors_s> direct_motors{ORB_ID(actuator_motors)};
    uORB::Subscription inputs{ORB_ID(raptor_input)};
    uORB::Subscription motors{ORB_ID(actuator_motors)};

    // Full state comes from Crazyflow, with ENU world, FLU body and xyzw
    // quaternion. The reduced probe mode instead supplies relative errors.
    bool sensors(const float *x, uint64_t stamp, bool activate, bool full_state)
    {
        vehicle_status_s state{};
        state.timestamp = stamp;
        state.nav_state = activate ? mode : vehicle_status_s::NAVIGATION_STATE_MANUAL;
        trajectory_setpoint_s ref{};
        ref.timestamp = stamp;
        vehicle_local_position_s p{};
        p.timestamp = p.timestamp_sample = stamp;
        vehicle_attitude_s a{};
        a.timestamp = a.timestamp_sample = stamp;
        vehicle_angular_velocity_s w{};
        w.timestamp = w.timestamp_sample = stamp;
        matrix::Quatf q;
        if (full_state) {
            // NED from ENU swaps east/north and negates up. FRD from FLU
            // rotates about body X. Apply both rotations to the attitude.
            constexpr float k = 0.7071067811865475f;
            const matrix::Quatf ned_from_enu{0.f, k, k, 0.f};
            const matrix::Quatf flu_from_frd{0.f, 1.f, 0.f, 0.f};
            const matrix::Quatf enu_from_flu{x[6], x[3], x[4], x[5]};
            q = ned_from_enu * enu_from_flu * flu_from_frd;
            p.x = x[1]; p.y = x[0]; p.z = -x[2];
            p.vx = x[8]; p.vy = x[7]; p.vz = -x[9];
            w.xyz[0] = x[10]; w.xyz[1] = -x[11]; w.xyz[2] = -x[12];
            ref.position[0] = x[14]; ref.position[1] = x[13]; ref.position[2] = -x[15];
            ref.velocity[0] = x[17]; ref.velocity[1] = x[16]; ref.velocity[2] = -x[18];
            ref.yaw = 1.5707963267948966f - x[19];
        } else {
            matrix::Quatf rel{matrix::Dcmf{x + 3}};
            q = matrix::Quatf{rel(0), rel(1), -rel(2), -rel(3)};
            p.x = x[0]; p.y = -x[1]; p.z = -x[2];
            p.vx = x[12]; p.vy = -x[13]; p.vz = -x[14];
            w.xyz[0] = x[15]; w.xyz[1] = -x[16]; w.xyz[2] = -x[17];
        }
        q.normalize();
        q.copyTo(a.q);
        // Publishing angular velocity last schedules mc_raptor on its work queue.
        return status.publish(state) && target.publish(ref) && position.publish(p)
               && attitude.publish(a) && gyro.publish(w);
    }

    bool native(const float *obs, Reply &reply, bool activate, bool full_state = false)
    {
        if (!sensors(obs, reply.timestamp, activate, full_state)) { return false; }
        raptor_input_s msg{};
        while (!inputs.update(&msg) || msg.timestamp_sample != reply.timestamp) {
            if (hrt_elapsed_time(&reply.timestamp) > 1000000) { return false; }
            px4_usleep(50);
        }
        if (msg.active != activate) { return false; }
        active = activate;
        std::copy_n(msg.previous_action, 4, reply.history);
        return true;
    }

    bool direct(const float *obs, Reply &reply)
    {
        cf_policy_step(obs, reply.action);
        actuator_motors_s msg{};
        msg.timestamp = msg.timestamp_sample = reply.timestamp;
        std::fill_n(msg.control, actuator_motors_s::NUM_CONTROLS, NAN);
        constexpr int order[] = {0, 2, 3, 1};
        for (int i = 0; i < 4; ++i) {
            msg.control[i] = 0.5f * (std::clamp(reply.action[order[i]], -1.f, 1.f) + 1.f);
        }
        std::copy_n(obs + 18, 4, reply.history);
        return direct_motors.publish(msg);
    }

public:
    bool init()
    {
        // This reduced board has no Commander. Acknowledge RAPTOR's actual
        // registration request locally; no arm command or hardware is involved.
        uORB::Subscription requests{ORB_ID(register_ext_component_request)};
        register_ext_component_request_s request{};
        if (!requests.copy(&request) || !request.register_mode) { return false; }
        register_ext_component_reply_s reply{};
        reply.timestamp = hrt_absolute_time();
        reply.request_id = request.request_id;
        reply.success = true;
        reply.mode_id = mode;
        return registration.publish(reply);
    }

    bool handle(const Request &request, Reply &reply)
    {
        reply.timestamp = hrt_absolute_time();
        reply.sequence = request.sequence;
        reply.backend = cf_policy_backend();
        switch (request.opcode) {
        case Request::Reset: {
            cf_policy_reset();
            float level[22]{};
            level[3] = level[7] = level[11] = 1.f;
            return !active || native(level, reply, false);
        }
        case Request::Direct:
            if (!direct(request.obs, reply)) { return false; }
            break;
        case Request::Native:
        case Request::State:
            if (!native(request.obs, reply, true, request.opcode == Request::State)) { return false; }
            break;
        case Request::Exit:
            return true;
        default:
            return false;
        }
        actuator_motors_s msg{};
        while (!motors.update(&msg) || msg.timestamp_sample != reply.timestamp) {
            if (hrt_elapsed_time(&reply.timestamp) > 1000000) { return false; }
            px4_usleep(50);
        }
        std::copy_n(msg.control, 4, reply.motors);
        if (request.opcode != Request::Direct) {
            constexpr int order[] = {0, 3, 1, 2};
            for (int i = 0; i < 4; ++i) {
                reply.action[i] = 2.f * reply.motors[order[i]] - 1.f;
            }
        }
        return true;
    }
};
} // namespace

extern "C" __EXPORT int cf_raptor_main(int argc, char *argv[])
{
    const char *fd_env = std::getenv("CF_SITL_FD");
    if (!fd_env) { return PX4_ERROR; }
    const int fd = std::atoi(fd_env);
    Bridge bridge;
    if (!bridge.init()) {
        PX4_ERR("mc_raptor registration unavailable");
        return PX4_ERROR;
    }
    Request request{};
    while (recv(fd, &request, sizeof(request), 0) == sizeof(request)) {
        Reply reply{};
        if (!bridge.handle(request, reply)) {
            PX4_ERR("uORB transaction failed, sequence %u", request.sequence);
            break;
        }
        if (send(fd, &reply, sizeof(reply), MSG_NOSIGNAL) != sizeof(reply)) { break; }
        if (request.opcode == Request::Exit) { return PX4_OK; }
    }
    return PX4_ERROR;
}
