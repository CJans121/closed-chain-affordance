// Randomized benchmark of the closed-chain IK formulations (PROJECTION vs LOOP_CLOSURE).
//
// For each query it samples a random start configuration (uniform within joint limits), a random affordance
// (rotation, translation or screw; random axis, location and goal) and a random task offset tau in {1, 2, 3, 4}
// (the affordance plus 0 to 3 controlled EE orientation joints, held at 0). Both formulations plan the same query
// with the same settings and a large IK iteration budget. Because each IK solve is deterministic given its warm
// start, a query yields a FULL trajectory under any smaller budget B exactly when every one of its points
// converged within B iterations here; this lets one run produce the whole success-vs-budget curve.
//
// Outputs (in output_dir):
//   bench_queries.csv  one row per (query, method)
//   bench_points.csv   one row per (query, method, trajectory point)
//   bench_iters.csv    per-iteration history for the first --history queries (converged points only)
//
// Usage:
//   cc_affordance_planner_benchmark --robot ur5|spot|kinova [--config <description yaml>] [--queries 500]
//       [--seed 1] [--budget 5000] [--points 10] [--accuracy 0.01] [--history 100] [--out .]
//       [--eps-ang 1e-4] [--eps-lin 1e-5]
// --config is required for spot and kinova (e.g. affordance_util/src/test/cca_spot_description.yaml).
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <affordance_util/affordance_util.hpp>
#include <cc_affordance_planner/cc_affordance_planner.hpp>
#include <cc_affordance_planner/cc_affordance_planner_interface.hpp>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace
{
struct Robot
{
    Eigen::MatrixXd slist;
    Eigen::Matrix4d M;
    Eigen::VectorXd lower, upper; // joint limits used to sample start configurations
};

Robot make_ur5()
{
    const double W2 = 0.082, L1 = 0.425, L2 = 0.392, H1 = 0.089, H2 = 0.095, W3 = 0.13585, W4 = 0.1197, W6 = 0.093;
    Eigen::MatrixXd q(3, 6), w(3, 6);
    q << 0, 0, L1, L1 + L2, L1 + L2, L1 + L2, 0, W3, W3 - W4, W3 - W4, W3 - W4 + W6, W3 - W4 + W6, H1, H1, H1, H1, H1,
        H1 - H2;
    w << 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, -1, 0;
    Robot r;
    r.slist.resize(6, 6);
    for (int i = 0; i < 6; ++i)
    {
        const Eigen::Vector3d wi = w.col(i), qi = q.col(i);
        r.slist.col(i) << wi, -wi.cross(qi);
    }
    r.M = Eigen::Matrix4d::Identity();
    r.M.block<3, 1>(0, 3) << L1 + L2, W3 - W4 + W6 + W2, H1 - H2;
    r.lower = Eigen::VectorXd::Constant(6, -M_PI);
    r.upper = Eigen::VectorXd::Constant(6, M_PI);
    return r;
}

Robot make_from_yaml(const std::string &path, const Eigen::VectorXd &lower, const Eigen::VectorXd &upper)
{
    const affordance_util::RobotConfig config = affordance_util::robot_builder(path);
    Robot r;
    r.slist = config.Slist;
    r.M = config.M;
    r.lower = lower;
    r.upper = upper;
    return r;
}

const char *description(const cc_affordance_planner::TrajectoryDescription d)
{
    using cc_affordance_planner::TrajectoryDescription;
    return d == TrajectoryDescription::FULL ? "FULL" : d == TrajectoryDescription::PARTIAL ? "PARTIAL" : "UNSET";
}

// Linear rate predicted by the convergence analysis (Appendix D) for the PROJECTION formulation at a solution:
// r = spectral radius of G = (S Nc^+ - Ns^+) Np N^+, with N = -Ns^+ Np and S selecting the secondary rows.
double predicted_projection_rate(const Eigen::MatrixXd &slist, const Eigen::VectorXd &solution, const int tau)
{
    const Eigen::MatrixXd Nc = affordance_util::JacobianSpace(slist, solution);
    const int n = static_cast<int>(Nc.cols());
    const Eigen::MatrixXd Np = Nc.leftCols(n - tau);
    const Eigen::MatrixXd Ns = Nc.rightCols(tau);
    const Eigen::MatrixXd pinv_Ns = Ns.completeOrthogonalDecomposition().pseudoInverse();
    const Eigen::MatrixXd pinv_Nc = Nc.completeOrthogonalDecomposition().pseudoInverse();
    const Eigen::MatrixXd N = -pinv_Ns * Np;
    const Eigen::MatrixXd pinv_N = N.completeOrthogonalDecomposition().pseudoInverse();
    const Eigen::MatrixXd G = (pinv_Nc.bottomRows(tau) - pinv_Ns) * Np * pinv_N;
    return G.eigenvalues().cwiseAbs().maxCoeff();
}

const char *type_name(const affordance_util::ScrewType t)
{
    using affordance_util::ScrewType;
    return t == ScrewType::ROTATION ? "rotation" : t == ScrewType::TRANSLATION ? "translation" : "screw";
}
} // namespace

int main(int argc, char **argv)
{
    std::map<std::string, std::string> args = {{"--robot", "ur5"},  {"--config", ""},   {"--queries", "500"},
                                               {"--seed", "1"},     {"--budget", "5000"}, {"--points", "10"},
                                               {"--accuracy", "0.01"}, {"--history", "100"}, {"--out", "."},
                                               {"--eps-ang", "1e-4"}, {"--eps-lin", "1e-5"}};
    for (int i = 1; i + 1 < argc; i += 2)
    {
        if (!args.count(argv[i]))
        {
            std::cerr << "Unknown argument " << argv[i] << "\n";
            return 1;
        }
        args[argv[i]] = argv[i + 1];
    }
    const std::string robot_name = args["--robot"];
    const int n_queries = std::stoi(args["--queries"]);
    const int budget = std::stoi(args["--budget"]);
    const int n_points = std::stoi(args["--points"]);
    const int n_history = std::stoi(args["--history"]);
    const double accuracy = std::stod(args["--accuracy"]);
    const double eps_ang = std::stod(args["--eps-ang"]);
    const double eps_lin = std::stod(args["--eps-lin"]);
    const std::string out = args["--out"];

    // Robot model and start-configuration limits (Spot arm and Kinova limits from their URDFs; continuous
    // Kinova joints and all UR5 joints sampled in [-pi, pi])
    Robot robot;
    if (robot_name == "ur5")
    {
        robot = make_ur5();
    }
    else if (robot_name == "spot" || robot_name == "kinova")
    {
        if (args["--config"].empty())
        {
            std::cerr << "--config <description yaml> is required for " << robot_name << "\n";
            return 1;
        }
        Eigen::VectorXd lo, hi;
        if (robot_name == "spot")
        {
            lo.resize(6);
            hi.resize(6);
            lo << -2.618, -3.1416, 0.0, -2.7925, -1.8326, -2.8798;
            hi << 3.1416, 0.5236, 3.1416, 2.7925, 1.8326, 2.8798;
        }
        else
        {
            lo.resize(7);
            hi.resize(7);
            lo << -M_PI, -2.41, -M_PI, -2.66, -M_PI, -2.23, -M_PI;
            hi << M_PI, 2.41, M_PI, 2.66, M_PI, 2.23, M_PI;
        }
        robot = make_from_yaml(args["--config"], lo, hi);
    }
    else
    {
        std::cerr << "Unknown robot " << robot_name << " (use ur5, spot or kinova)\n";
        return 1;
    }
    const int n_joints = static_cast<int>(robot.slist.cols());

    std::mt19937 rng(std::stoul(args["--seed"]));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    auto uniform = [&](double a, double b) { return a + (b - a) * unit(rng); };
    auto random_unit_vector = [&]() {
        Eigen::Vector3d v(normal(rng), normal(rng), normal(rng));
        return Eigen::Vector3d(v.normalized());
    };

    std::ofstream fq(out + "/bench_queries.csv"), fp(out + "/bench_points.csv"), fi(out + "/bench_iters.csv");
    if (!fq || !fp || !fi)
    {
        std::cerr << "Cannot write CSV files to '" << out << "'\n";
        return 1;
    }
    fq << std::setprecision(10)
       << "robot,query,method,type,tau,goal,start_sv_ratio,result,points_solved,points_total,max_point_iters,"
          "total_iters,planning_time_us\n";
    fp << std::setprecision(10)
       << "robot,query,method,tau,point,iterations,converged,closure_err_ang,closure_err_lin,theta_s_err,"
          "predicted_rate\n";
    fi << std::setprecision(10)
       << "robot,query,method,tau,point,iteration,closure_err_ang,closure_err_lin,theta_s_err,step_norm\n";

    using cc_affordance_planner::IkFormulation;
    const std::vector<std::pair<std::string, IkFormulation>> methods = {{"projection", IkFormulation::PROJECTION},
                                                                        {"loop_closure", IkFormulation::LOOP_CLOSURE}};
    const affordance_util::ScrewType types[3] = {affordance_util::ScrewType::ROTATION,
                                                 affordance_util::ScrewType::TRANSLATION,
                                                 affordance_util::ScrewType::SCREW};

    for (int qi = 0; qi < n_queries; ++qi)
    {
        // Sample the query (identical for both methods)
        Eigen::VectorXd start(n_joints);
        for (int j = 0; j < n_joints; ++j)
        {
            start(j) = uniform(robot.lower(j), robot.upper(j));
        }
        const affordance_util::ScrewType type = types[static_cast<int>(uniform(0, 3)) % 3];
        const int tau = 1 + static_cast<int>(uniform(0, 4)) % 4;
        const Eigen::Vector3d axis = random_unit_vector();
        const Eigen::Matrix4d ee = affordance_util::FKinSpace(robot.M, robot.slist, start);
        const Eigen::Vector3d location = ee.block<3, 1>(0, 3) + uniform(0.05, 0.25) * random_unit_vector();
        const double pitch = uniform(0.02, 0.1);
        const double sign = unit(rng) < 0.5 ? -1.0 : 1.0;
        const double goal =
            sign * (type == affordance_util::ScrewType::TRANSLATION ? uniform(0.05, 0.25) : uniform(0.5, 1.5));

        // Conditioning of the robot at the start (smallest / largest singular value of the space Jacobian)
        const Eigen::MatrixXd J = affordance_util::JacobianSpace(robot.slist, start);
        const Eigen::VectorXd sv = Eigen::JacobiSVD<Eigen::MatrixXd>(J).singularValues();
        const double sv_ratio = sv(sv.size() - 1) / sv(0);

        affordance_util::RobotDescription robot_description;
        robot_description.slist = robot.slist;
        robot_description.M = robot.M;
        robot_description.joint_states = start;
        robot_description.gripper_state = 0;

        affordance_util::ScrewInfo aff;
        aff.type = type;
        aff.axis = axis;
        aff.location = location;
        if (type == affordance_util::ScrewType::SCREW)
        {
            aff.pitch = pitch;
        }

        cc_affordance_planner::TaskDescription task_description;
        task_description.affordance_info = aff;
        task_description.trajectory_density = n_points;
        task_description.goal.affordance = goal;
        if (tau > 1)
        {
            task_description.goal.ee_orientation = Eigen::VectorXd::Zero(tau - 1);
        }

        for (const auto &[method_name, formulation] : methods)
        {
            cc_affordance_planner::PlannerConfig config;
            config.accuracy = accuracy;
            config.closure_err_threshold_ang = eps_ang;
            config.closure_err_threshold_lin = eps_lin;
            config.ik_max_itr = budget;
            config.update_method = cc_affordance_planner::UpdateMethod::INVERSE;
            config.ik_formulation = formulation;
            config.record_ik_stats = true;
            config.record_ik_history = qi < n_history;

            cc_affordance_planner::CcAffordancePlannerInterface planner(config);
            cc_affordance_planner::PlannerResult result;
            try
            {
                result = planner.generate_joint_trajectory(robot_description, task_description);
            }
            catch (const std::exception &e)
            {
                std::cerr << "query " << qi << " (" << method_name << "): " << e.what() << "\n";
                continue;
            }

            int solved = 0, max_iters = 0;
            long total_iters = 0;
            for (size_t k = 0; k < result.ik_stats.size(); ++k)
            {
                const auto &s = result.ik_stats[k];
                solved += s.converged;
                max_iters = std::max(max_iters, s.iterations);
                total_iters += s.iterations;
                const bool predict = formulation == IkFormulation::PROJECTION && s.converged &&
                                     s.solution.size() == result.ik_slist.cols();
                fp << robot_name << ',' << qi << ',' << method_name << ',' << tau << ',' << k + 1 << ','
                   << s.iterations << ',' << (s.converged ? 1 : 0) << ',' << s.closure_err_ang << ','
                   << s.closure_err_lin << ',' << s.theta_s_err << ','
                   << (predict ? predicted_projection_rate(result.ik_slist, s.solution, tau) : std::nan("")) << '\n';
                if (s.converged)
                {
                    for (const auto &h : s.history)
                    {
                        fi << robot_name << ',' << qi << ',' << method_name << ',' << tau << ',' << k + 1 << ','
                           << h.iteration << ',' << h.closure_err_ang << ',' << h.closure_err_lin << ','
                           << h.theta_s_err << ',' << h.step_norm << '\n';
                    }
                }
            }
            fq << robot_name << ',' << qi << ',' << method_name << ',' << type_name(type) << ',' << tau << ','
               << goal << ',' << sv_ratio << ',' << description(result.trajectory_description) << ',' << solved
               << ',' << result.ik_stats.size() << ',' << max_iters << ',' << total_iters << ','
               << result.planning_time.count() << '\n';
        }
        if ((qi + 1) % 50 == 0)
        {
            std::cout << robot_name << ": " << qi + 1 << "/" << n_queries << " queries\n" << std::flush;
        }
    }
    std::cout << "Wrote " << out << "/bench_queries.csv, bench_points.csv, bench_iters.csv\n";
    return 0;
}
