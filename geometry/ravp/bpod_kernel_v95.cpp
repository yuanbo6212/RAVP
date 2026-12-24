// BPOD quadrature on the native five-point camera and finite planar beliefs.
#include <algorithm>
#include <cmath>

namespace {
constexpr double kPitchCos = 0.86602540378443865;
constexpr double kPitchSin = -0.5;
constexpr double kTanHalfHorizontal = 1.1917535925942100;
constexpr double kTanHalfVertical = 0.8390996311772799;
constexpr double kPoints[5][3] = {{0., 0., 0.}, {0.25, 0., 0.}, {-0.25, 0., 0.},
                                 {0., 0., 0.5}, {0., 0., -0.5}};

bool intersects(const double* origin, const double* endpoint, const double* low, const double* high) {
    double enter = 0.0, leave = 1.0;
    for (int i = 0; i < 3; ++i) {
        const double delta = endpoint[i] - origin[i];
        if (std::abs(delta) <= 1.e-12) {
            if (origin[i] < low[i] || origin[i] > high[i]) {
                return false;
            }
            continue;
        }
        const double a = (low[i] - origin[i]) / delta, b = (high[i] - origin[i]) / delta;
        enter = std::max(enter, std::min(a, b));
        leave = std::min(leave, std::max(a, b));
        if (enter > leave) {
            return false;
        }
    }
    return true;
}

bool visible(const double* origin, double yaw, const double* intent, const double* walls, int wall_count,
             const double* buses, const double* half, int bus_count) {
    const double cosine = std::cos(yaw), sine = std::sin(yaw);
    int count = 0;
    for (int point = 0; point < 5; ++point) {
        if (count + (5 - point) < 3) {
            break;
        }
        const double endpoint[] = {intent[0] + kPoints[point][0], intent[1], intent[2] + kPoints[point][2]};
        const double dx = endpoint[0] - origin[0], dy = endpoint[1] - origin[1], dz = endpoint[2] - origin[2];
        const double horizontal = cosine * dx + sine * dy;
        const double forward = kPitchCos * horizontal + kPitchSin * dz;
        const double right = -sine * dx + cosine * dy;
        const double up = -kPitchSin * horizontal + kPitchCos * dz;
        const double distance_squared = dx * dx + dy * dy + dz * dz;
        if (forward <= 1.e-10 || std::abs(right) > forward * kTanHalfHorizontal + 1.e-12 ||
            std::abs(up) > forward * kTanHalfVertical + 1.e-12 ||
            distance_squared > 625.00000000005 || distance_squared <= 1.e-20) {
            continue;
        }
        bool blocked = false;
        for (int j = 0; j < wall_count && !blocked; ++j) {
            blocked = intersects(origin, endpoint, walls + 6 * j, walls + 6 * j + 3);
        }
        for (int j = 0; j < bus_count && !blocked; ++j) {
            double low[3], high[3];
            for (int i = 0; i < 3; ++i) {
                low[i] = buses[3 * j + i] - half[3 * j + i];
                high[i] = buses[3 * j + i] + half[3 * j + i];
            }
            blocked = intersects(origin, endpoint, low, high);
        }
        if (!blocked && ++count == 3) {
            return true;
        }
    }
    return false;
}

double hit_probability(const double* state, double altitude, const double* target, const double* walls,
                       int wall_count, const double* buses, const double* half, int bus_count,
                       double target_sigma, double robot_sigma, double yaw_sigma) {
    double accumulated = 0.0;
    // Central weight .2, ten axial weights .08. The +/-2.5 sigma points
    // reproduce all five diagonal marginals' first two moments.
    for (int point = -1; point < 10; ++point) {
        double origin[] = {state[0], state[1], altitude};
        double intent[] = {target[0], target[1], target[2]};
        double yaw = state[4];
        if (point >= 0) {
            const int dim = point / 2;
            const double offset = point % 2 == 0 ? -2.5 : 2.5;
            if (dim < 2) {
                intent[dim] += offset * target_sigma;
            } else if (dim < 4) {
                origin[dim - 2] += offset * robot_sigma;
            } else {
                yaw += offset * yaw_sigma;
            }
        }
        if (visible(origin, yaw, intent, walls, wall_count, buses, half, bus_count)) {
            accumulated += point < 0 ? .2 : .08;
        }
    }
    return std::clamp(accumulated, 0.0, 1.0);
}

struct Covariance {
    double pp, pv, vv;

    void propagate(double h, double accel_density) {
        pp += 2.0 * h * pv + h * h * vv + accel_density * h * h * h / 3.0;
        pv += h * vv + accel_density * h * h / 2.0;
        vv += accel_density * h;
    }
};
}  // namespace

extern "C" double bpod_geometry(const double* state, double altitude, const double* target,
                                const double* walls, int wall_count, const double* buses,
                                const double* half, int bus_count) {
    const double origin[] = {state[0], state[1], altitude};
    return visible(origin, state[4], target, walls, wall_count, buses, half, bus_count);
}

extern "C" void bpod_score(const double* paths, const double* targets, const double* buses,
                          const double* walls, const double* bus_half, const double* ages,
                          int count, int steps, int modes, int wall_count, int bus_count,
                          double dt, double altitude, const double* parameters, double* output) {
    const double pos_var = parameters[0], vel_var = parameters[1], measurement_var = parameters[2];
    const double target_q = parameters[3], robot_q = parameters[4], yaw_q = parameters[5];
    const double waiting_age = parameters[6];
    for (int candidate = 0; candidate < count; ++candidate) {
        for (int mode = 0; mode < modes; ++mode) {
            Covariance p{pos_var, 0.0, vel_var};
            p.propagate(ages[mode], target_q);
            double entropy_sum = 0.0, miss_sum = 0.0;
            for (int step = 1; step < steps; ++step) {
                p.propagate(dt, target_q);
                const double age = waiting_age + dt * step;
                const double robot_sigma = std::sqrt(robot_q * age * age * age / 3.0);
                const double yaw_sigma = std::sqrt(yaw_q * age);
                const int joint = step * modes + mode;
                const double pd = hit_probability(paths + 5 * (candidate * steps + step), altitude,
                    targets + 3 * joint, walls, wall_count, buses + 3 * bus_count * joint, bus_half, bus_count,
                    std::sqrt(p.pp), robot_sigma, yaw_sigma);
                // P+ = (1-p_D) P- + p_D (P- - K H P-), with an XY measurement.
                const double shrinkage = pd / (p.pp + measurement_var);
                const double pp = p.pp, pv = p.pv;
                p.pp -= shrinkage * pp * pp;
                p.pv -= shrinkage * pp * pv;
                p.vv -= shrinkage * pv * pv;
                // The four-state covariance has two identical independent 2x2 axes.
                entropy_sum += std::log(std::max(p.pp * p.vv - p.pv * p.pv, 1.e-24)) * dt;
                miss_sum += (1.0 - pd) * dt;
            }
            const int index = 3 * (candidate * modes + mode);
            output[index] = entropy_sum;
            output[index + 1] = miss_sum;
            output[index + 2] = 2.0 * (p.pp + p.vv);
        }
    }
}
