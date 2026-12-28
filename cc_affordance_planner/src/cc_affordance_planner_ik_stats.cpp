// Runs the closed-chain affordance planner on a set of UR5 tasks with both IK formulations (PROJECTION and
// LOOP_CLOSURE), records the IK diagnostics, and writes them to two CSV files for plotting:
//   ik_points.csv : one row per IK solve (trajectory point)
//   ik_iters.csv  : one row per IK iteration (iteration 0 = starting guess)
//
// Usage: cc_affordance_planner_ik_stats [output_dir] [accuracy] [closure_err_threshold_ang] [closure_err_threshold_lin]
//   defaults: .  0.01  1e-4  1e-5
#include <Eigen/Core>
#include <affordance_util/affordance_util.hpp>
#include <cc_affordance_planner/cc_affordance_planner.hpp>
#include <cc_affordance_planner/cc_affordance_planner_interface.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace
{
struct Case
{
    std::string name;
    affordance_util::ScrewType type;
    affordance_util::Axis axis;
    double pitch;
    double goal;
    int n_orient; // number of controlled EE orientation joints (task offset tau = 1 + n_orient)
    Eigen::VectorXd start;
    int density;
};

const char *description(const cc_affordance_planner::TrajectoryDescription d)
{
    using cc_affordance_planner::TrajectoryDescription;
    return d == TrajectoryDescription::FULL ? "FULL" : d == TrajectoryDescription::PARTIAL ? "PARTIAL" : "UNSET";
}
} // namespace

int main(int argc, char **argv)
{
    const std::string out_dir = argc > 1 ? argv[1] : ".";
    const double accuracy = argc > 2 ? std::stod(argv[2]) : 0.01;
    const double eps_ang = argc > 3 ? std::stod(argv[3]) : 1e-4;
    const double eps_lin = argc > 4 ? std::stod(argv[4]) : 1e-5;

    // UR5 screw axes and home EE pose (same robot as cc_affordance_planner_tester)
    const double W2 = 0.082, L1 = 0.425, L2 = 0.392, H1 = 0.089, H2 = 0.095, W3 = 0.13585, W4 = 0.1197, W6 = 0.093;
    Eigen::MatrixXd q(3, 6), w(3, 6), slist(6, 6);
    q << 0, 0, L1, L1 + L2, L1 + L2, L1 + L2, 0, W3, W3 - W4, W3 - W4, W3 - W4 + W6, W3 - W4 + W6, H1, H1, H1, H1, H1,
        H1 - H2;
    w << 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, -1, 0;
    for (int i = 0; i < 6; ++i)
    {
        const Eigen::Vector3d wi = w.col(i), qi = q.col(i);
        slist.col(i) << wi, -wi.cross(qi);
    }
    Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
    M.block<3, 1>(0, 3) << L1 + L2, W3 - W4 + W6 + W2, H1 - H2;

    const Eigen::VectorXd home = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd pose2(6);
    pose2 << 0.3, -1.1, 1.4, -1.6, -1.5, 0.4;

    using affordance_util::Axis;
    using affordance_util::ScrewType;
    const std::vector<Case> cases = {
        {"rot_tau1_home", ScrewType::ROTATION, Axis::X_MINUS, 0, 1.5, 0, home, 15},
        {"trans_tau1_home", ScrewType::TRANSLATION, Axis::X_MINUS, 0, 0.3, 0, home, 15},
        {"screw_tau1_home", ScrewType::SCREW, Axis::X_MINUS, 0.05, 1.5, 0, home, 15},
        {"rot_tau4_home", ScrewType::ROTATION, Axis::X_MINUS, 0, 1.0, 3, home, 10},
        {"rot_tau1_pose2", ScrewType::ROTATION, Axis::Z, 0, 2.0, 0, pose2, 20},
        {"trans_tau1_pose2", ScrewType::TRANSLATION, Axis::Y, 0, 0.3, 0, pose2, 15},
        {"rot_tau2_pose2", ScrewType::ROTATION, Axis::Z, 0, 1.0, 1, pose2, 10},
        {"rot_tau4_pose2", ScrewType::ROTATION, Axis::Z, 0, 1.0, 3, pose2, 10},
        {"rot_long_home", ScrewType::ROTATION, Axis::X_MINUS, 0, 12.0, 0, home, 60},
    };

    using cc_affordance_planner::IkFormulation;
    const std::vector<std::pair<std::string, IkFormulation>> methods = {{"projection", IkFormulation::PROJECTION},
                                                                        {"loop_closure", IkFormulation::LOOP_CLOSURE}};

    std::ofstream points(out_dir + "/ik_points.csv");
    std::ofstream iters(out_dir + "/ik_iters.csv");
    if (!points || !iters)
    {
        std::cerr << "Cannot write CSV files to '" << out_dir << "'\n";
        return 1;
    }
    points << std::setprecision(10)
           << "method,task,point,iterations,closure_err_ang,closure_err_lin,theta_s_err,converged,solve_time_us\n";
    iters << std::setprecision(10) << "method,task,point,iteration,closure_err_ang,closure_err_lin,theta_s_err,step_norm\n";

    std::cout << std::left << std::setw(14) << "method" << std::setw(20) << "task" << std::setw(9) << "result"
              << std::setw(8) << "points" << std::setw(12) << "iterations" << std::setw(10) << "time_us" << "\n";

    for (const auto &[method_name, formulation] : methods)
    {
        for (const auto &c : cases)
        {
            affordance_util::RobotDescription robot_description;
            robot_description.slist = slist;
            robot_description.M = M;
            robot_description.joint_states = c.start;
            robot_description.gripper_state = 0;

            // Affordance placed 0.1 m from the start EE position
            const Eigen::Matrix4d ee = affordance_util::FKinSpace(M, slist, c.start);
            affordance_util::ScrewInfo aff;
            aff.type = c.type;
            aff.axis = affordance_util::axis_to_vec(c.axis);
            aff.location = ee.block<3, 1>(0, 3) + Eigen::Vector3d(0, -0.1, 0);
            if (c.type == ScrewType::SCREW)
            {
                aff.pitch = c.pitch;
            }

            cc_affordance_planner::TaskDescription task_description;
            task_description.affordance_info = aff;
            task_description.trajectory_density = c.density;
            task_description.goal.affordance = c.goal;
            if (c.n_orient > 0)
            {
                task_description.goal.ee_orientation = Eigen::VectorXd::Zero(c.n_orient);
            }

            cc_affordance_planner::PlannerConfig config;
            config.accuracy = accuracy;
            config.closure_err_threshold_ang = eps_ang;
            config.closure_err_threshold_lin = eps_lin;
            config.update_method = cc_affordance_planner::UpdateMethod::INVERSE;
            config.ik_formulation = formulation;
            config.record_ik_history = true; // also enables per-solve stats

            cc_affordance_planner::CcAffordancePlannerInterface planner(config);
            cc_affordance_planner::PlannerResult result;
            try
            {
                result = planner.generate_joint_trajectory(robot_description, task_description);
            }
            catch (const std::exception &e)
            {
                std::cerr << method_name << " / " << c.name << ": " << e.what() << "\n";
                continue;
            }

            long total_iterations = 0;
            for (size_t k = 0; k < result.ik_stats.size(); ++k)
            {
                const auto &s = result.ik_stats[k];
                total_iterations += s.iterations;
                points << method_name << ',' << c.name << ',' << k + 1 << ',' << s.iterations << ','
                       << s.closure_err_ang << ',' << s.closure_err_lin << ',' << s.theta_s_err << ','
                       << (s.converged ? 1 : 0) << ',' << s.solve_time.count() << '\n';
                for (const auto &h : s.history)
                {
                    iters << method_name << ',' << c.name << ',' << k + 1 << ',' << h.iteration << ','
                          << h.closure_err_ang << ',' << h.closure_err_lin << ',' << h.theta_s_err << ','
                          << h.step_norm << '\n';
                }
            }

            std::cout << std::left << std::setw(14) << method_name << std::setw(20) << c.name << std::setw(9)
                      << description(result.trajectory_description) << std::setw(8) << result.joint_trajectory.size()
                      << std::setw(12) << total_iterations << std::setw(10) << result.planning_time.count() << "\n";
        }
    }

    std::cout << "Wrote " << out_dir << "/ik_points.csv and " << out_dir << "/ik_iters.csv\n";
    return 0;
}
