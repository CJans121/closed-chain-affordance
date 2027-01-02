#include <affordance_util/affordance_util.hpp>
#include <cc_affordance_planner/cc_affordance_planner.hpp>

namespace cc_affordance_planner
{
// Closure-error helper defined with the LOOP_CLOSURE code below; also used by the IK diagnostics
namespace
{
Eigen::VectorXd closure_error(const Eigen::MatrixXd &slist, const Eigen::VectorXd &thetalist);
} // namespace

TaskDescription::TaskDescription(const PlanningType &planningType)
{

    if (planningType == PlanningType::EE_ORIENTATION_ONLY)
    {
        // Model Setting -- EE_ORIENTATION_ONLY is simply a special case of the AFFORDANCE motion
        motion_type = cc_affordance_planner::MotionType::AFFORDANCE;
        vir_screw_order = affordance_util::VirtualScrewOrder::NONE;

        // Affordance Info
        affordance_info.type = affordance_util::ScrewType::ROTATION;
        affordance_info_from.method = affordance_util::PoseSpecificationMethod::FROM_FK;
    }
    else if (planningType == PlanningType::CARTESIAN_GOAL)
    {
        // Model Setting -- CARTESIAN_GOAL is simply a special case of the APPROACH motion
        motion_type = cc_affordance_planner::MotionType::APPROACH;
        vir_screw_order = affordance_util::VirtualScrewOrder::NONE;

        // Affordance Info
        affordance_info.type = affordance_util::ScrewType::ROTATION;

        // The cartesian goal is simply the affordance reference pose i.e. a pose at which the affordance is zero for
        // the APPROACH motion. Doesn't matter what affordance we chose since at its zero, the affordance has not caused
        // any transformation yet.
        affordance_info.axis = Eigen::Vector3d::Ones().normalized(); // A random axis
        affordance_info.location = Eigen::Vector3d::Ones(); // A random location
        constexpr double eps = 1e-5; // An epsilon
        goal.affordance = eps;
    }
    else if (planningType == PlanningType::APPROACH)
    {
        // Model Setting -- Set to common use-case default values
        motion_type = cc_affordance_planner::MotionType::APPROACH;
        vir_screw_order = affordance_util::VirtualScrewOrder::NONE; // Constrain the EE orientation to what's dictated
                                                                    // by the approach path
    }
}

void CcAffordancePlannerTranspose::update_theta_p(Eigen::VectorXd &theta_p, const Eigen::VectorXd &theta_sd,
                                                  const Eigen::VectorXd &theta_s, const Eigen::MatrixXd &N)
{

    //**Alg2:L11: Update theta_p using Eqn. 24 but approximate the inverse with transpose
    const Eigen::VectorXd delta_theta_p = N.transpose() * (theta_sd - theta_s);

    // Update thate_p using Newton-Raphson
    theta_p += delta_theta_p;
}

void CcAffordancePlannerInverse::update_theta_p(Eigen::VectorXd &theta_p, const Eigen::VectorXd &theta_sd,
                                                const Eigen::VectorXd &theta_s, const Eigen::MatrixXd &N)
{

    const Eigen::MatrixXd pinv_N = N.completeOrthogonalDecomposition().pseudoInverse(); // pseudo-inverse of N
    const double cond_N = N.norm() * pinv_N.norm();
    Eigen::VectorXd delta_theta_p(nof_pjoints_);

    // If N is near-singular use Damped Least Squares
    if (cond_N > cond_N_threshold_)
    {
        dls_flag_ = true;
        const Eigen::MatrixXd NNt = N * N.transpose();
        const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(NNt.rows(), NNt.cols());

        // Compute delta_theta_p using the Damped-Least-Squares method
        delta_theta_p = N.transpose() *
                        ((NNt + std::pow(lambda_, 2) * I).completeOrthogonalDecomposition().pseudoInverse()) *
                        (theta_sd - theta_s);
    }
    else // Use the regular inverse method
    {
        //**Alg2:L11: Update theta_p using Eqn. 24
        delta_theta_p = pinv_N * (theta_sd - theta_s);
    }

    // Update thate_p using Newton-Raphson
    theta_p += delta_theta_p;
}
CcAffordancePlanner::CcAffordancePlanner(const PlannerConfig &plannerConfig)
    : accuracy_(plannerConfig.accuracy),
      eps_rw_(plannerConfig.closure_err_threshold_ang),
      eps_rv_(plannerConfig.closure_err_threshold_lin),
      max_itr_l_(plannerConfig.ik_max_itr)
{
    ik_formulation_ = plannerConfig.ik_formulation;
    closure_damping_ = plannerConfig.closure_damping;
    damping_threshold_ = plannerConfig.damping_threshold;
    max_damping_ = plannerConfig.max_damping;
    record_ik_history_ = plannerConfig.record_ik_history;
    record_ik_stats_ = plannerConfig.record_ik_stats || plannerConfig.record_ik_history;
}

PlannerResult CcAffordancePlanner::generate_approach_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                                             const Eigen::VectorXd &theta_sdf,
                                                                             const size_t &task_offset_tau,
                                                                             const int &stepper_max_itr_m,
                                                                             std::stop_token st)
{

    auto start_time = std::chrono::high_resolution_clock::now(); // Monitor clock to track planning time

    PlannerResult plannerResult; // Result of the planner
    ik_stats_.clear(); // IK diagnostics for this trajectory (filled only if enabled)

    // Clamp theta_sdf to minimum goal magnitude to avoid potential numerical issues
    const Eigen::VectorXd theta_sdf_clamped = affordance_util::clamp_to_magnitude_minimum(theta_sdf, goal_min_);

    // Extract affordance and approach goals
    const double theta_adf = theta_sdf_clamped.tail(1)(0); // affordance screw goal
    const double theta_pdf = theta_sdf_clamped.tail(2)(0); // approach screw goal

    //**Alg1:L1: Define affordance step, deltatheta_a
    const double deltatheta_a = theta_adf / (stepper_max_itr_m - 1);
    const double deltatheta_p = theta_pdf / (stepper_max_itr_m - 1);

    //** Alg1:L2: Determine relevant matrix and vector sizes based on task_offset_tau
    nof_pjoints_ = slist.cols() - task_offset_tau;
    nof_sjoints_ = task_offset_tau;

    /// Compute the elementwise error tolerance for seconday joint goals
    theta_s_tol_ = theta_sdf_clamped;
    theta_s_tol_.tail(1)(0) = deltatheta_a;
    theta_s_tol_.tail(2)(0) = deltatheta_p;
    theta_s_tol_ = (accuracy_ * theta_s_tol_).cwiseAbs();

    //**Alg1:L3 and Alg1:L2: Set start guesses and step goal
    Eigen::VectorXd theta_sg = Eigen::VectorXd::Zero(nof_sjoints_);
    Eigen::VectorXd theta_pg = Eigen::VectorXd::Zero(nof_pjoints_);
    Eigen::VectorXd theta_sd = theta_sdf_clamped; // We set the affordance goal in the loop in reference to the start state
    theta_sd.tail(2).setConstant(0); // start approach and affordance goals at 0 but gripper orientation as specified

    //**Alg1:L4: Compute no. of iterations, stepper_max_itr_m to final goal: Passed in as planner config

    //**Alg1:L5: Initialize loop counter, loop_counter_k; success counter, success_counter_s
    int loop_counter_k = 0;
    int success_counter_s = 0;

    while (loop_counter_k < (stepper_max_itr_m - 1) && !st.stop_requested()) //**Alg1:L6
    {
        loop_counter_k = loop_counter_k + 1; //**Alg1:L7:

        //**Alg1:L8: Update aff and approach step goal:
        // Set the affordance step goal as aff_step away from the current pose. Affordance is the last element of
        // theta_sd
        theta_sd(nof_sjoints_ - 1) = theta_sd(nof_sjoints_ - 1) - deltatheta_a;
        theta_sd(nof_sjoints_ - 2) = theta_sd(nof_sjoints_ - 2) - deltatheta_p;

        //**Alg1:L13: Call Algorithm 2 with args, theta_sd, theta_pg, theta_sg, slist
        std::optional<Eigen::VectorXd> ik_result = this->call_cc_ik_solver(slist, theta_pg, theta_sg, theta_sd, st);

        if (ik_result.has_value()) //**Alg1:L14
        {
            //**Alg1:L15: Record solution, theta_p, theta_sg
            const Eigen::VectorXd &traj_point = ik_result.value();
            plannerResult.joint_trajectory.push_back(traj_point); // recorded as a point in the trajectory solution

            //**Alg1:L16 Update guesses, theta_pg, theta_sg
            theta_sg = traj_point.tail(nof_sjoints_);
            theta_pg = traj_point.head(nof_pjoints_);

            success_counter_s = success_counter_s + 1; //**Alg1:L17
        }                                              //**Alg1:L18

    } //**Alg1:L19

    // Capture the planning time
    auto end_time = std::chrono::high_resolution_clock::now();
    plannerResult.planning_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);

    // Set planning result
    if (!plannerResult.joint_trajectory.empty())
    {
        plannerResult.success = true;

        if (loop_counter_k == success_counter_s)
        {
            plannerResult.trajectory_description = TrajectoryDescription::FULL;
        }
        else
        {
            plannerResult.trajectory_description = TrajectoryDescription::PARTIAL;
        }
    }
    else
    {
        plannerResult.success = false;
        plannerResult.trajectory_description = TrajectoryDescription::UNSET;
    }

    // Indicate if DLS was used
    plannerResult.update_trail = dls_flag_ ? "dls and " : plannerResult.update_trail;

    plannerResult.ik_stats = ik_stats_; // empty unless IK diagnostics are enabled
    if (record_ik_stats_)
    {
        plannerResult.ik_slist = slist;
    }
    return plannerResult;
}

PlannerResult CcAffordancePlanner::generate_approach_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                                             const Eigen::VectorXd &theta_sdf,
                                                                             const size_t &task_offset_tau,
                                                                             const int &stepper_max_itr_m)
{

    auto start_time = std::chrono::high_resolution_clock::now(); // Monitor clock to track planning time

    PlannerResult plannerResult; // Result of the planner
    ik_stats_.clear(); // IK diagnostics for this trajectory (filled only if enabled)

    // Clamp theta_sdf to minimum goal magnitude to avoid potential numerical issues
    const Eigen::VectorXd theta_sdf_clamped = affordance_util::clamp_to_magnitude_minimum(theta_sdf, goal_min_);

    // Extract affordance and approach goals
    const double theta_adf = theta_sdf_clamped.tail(1)(0); // affordance screw goal
    const double theta_pdf = theta_sdf_clamped.tail(2)(0); // approach screw goal

    //**Alg1:L1: Define affordance step, deltatheta_a
    const double deltatheta_a = theta_adf / (stepper_max_itr_m - 1);
    const double deltatheta_p = theta_pdf / (stepper_max_itr_m - 1);

    //** Alg1:L2: Determine relevant matrix and vector sizes based on task_offset_tau
    nof_pjoints_ = slist.cols() - task_offset_tau;
    nof_sjoints_ = task_offset_tau;

    /// Compute the elementwise error tolerance for seconday joint goals
    theta_s_tol_ = theta_sdf_clamped;
    theta_s_tol_.tail(1)(0) = deltatheta_a;
    theta_s_tol_.tail(2)(0) = deltatheta_p;
    theta_s_tol_ = (accuracy_ * theta_s_tol_).cwiseAbs();

    //**Alg1:L3 and Alg1:L2: Set start guesses and step goal
    Eigen::VectorXd theta_sg = Eigen::VectorXd::Zero(nof_sjoints_);
    Eigen::VectorXd theta_pg = Eigen::VectorXd::Zero(nof_pjoints_);
    Eigen::VectorXd theta_sd = theta_sdf_clamped; // We set the affordance goal in the loop in reference to the start state
    theta_sd.tail(2).setConstant(0); // start approach and affordance goals at 0 but gripper orientation as specified

    //**Alg1:L4: Compute no. of iterations, stepper_max_itr_m to final goal: Passed in as planner config

    //**Alg1:L5: Initialize loop counter, loop_counter_k; success counter, success_counter_s
    int loop_counter_k = 0;
    int success_counter_s = 0;

    while (loop_counter_k < (stepper_max_itr_m - 1)) //**Alg1:L6
    {

        loop_counter_k = loop_counter_k + 1; //**Alg1:L7:

        //**Alg1:L8: Update aff and approach step goal:
        // Set the affordance step goal as aff_step away from the current pose. Affordance is the last element of
        // theta_sd
        theta_sd(nof_sjoints_ - 1) = theta_sd(nof_sjoints_ - 1) - deltatheta_a;
        theta_sd(nof_sjoints_ - 2) = theta_sd(nof_sjoints_ - 2) - deltatheta_p;

        //**Alg1:L13: Call Algorithm 2 with args, theta_sd, theta_pg, theta_sg, slist
        std::optional<Eigen::VectorXd> ik_result = this->call_cc_ik_solver(slist, theta_pg, theta_sg, theta_sd);

        if (ik_result.has_value()) //**Alg1:L14
        {
            //**Alg1:L15: Record solution, theta_p, theta_sg
            const Eigen::VectorXd &traj_point = ik_result.value();
            plannerResult.joint_trajectory.push_back(traj_point); // recorded as a point in the trajectory solution

            //**Alg1:L16 Update guesses, theta_pg, theta_sg
            theta_sg = traj_point.tail(nof_sjoints_);
            theta_pg = traj_point.head(nof_pjoints_);

            success_counter_s = success_counter_s + 1; //**Alg1:L17
        }                                              //**Alg1:L18

    } //**Alg1:L19

    // Capture the planning time
    auto end_time = std::chrono::high_resolution_clock::now();
    plannerResult.planning_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);

    // Set planning result
    if (!plannerResult.joint_trajectory.empty())
    {
        plannerResult.success = true;

        if (loop_counter_k == success_counter_s)
        {
            plannerResult.trajectory_description = TrajectoryDescription::FULL;
        }
        else
        {
            plannerResult.trajectory_description = TrajectoryDescription::PARTIAL;
        }
    }
    else
    {
        plannerResult.success = false;
        plannerResult.trajectory_description = TrajectoryDescription::UNSET;
    }

    // Indicate if DLS was used
    plannerResult.update_trail = dls_flag_ ? "dls and " : plannerResult.update_trail;

    plannerResult.ik_stats = ik_stats_; // empty unless IK diagnostics are enabled
    if (record_ik_stats_)
    {
        plannerResult.ik_slist = slist;
    }
    return plannerResult;
}

PlannerResult CcAffordancePlanner::generate_affordance_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                                               const Eigen::VectorXd &theta_sdf,
                                                                               const size_t &task_offset_tau,
                                                                               const int &stepper_max_itr_m,
                                                                               std::stop_token st)
{

    auto start_time = std::chrono::high_resolution_clock::now(); // Monitor clock to track planning time

    PlannerResult plannerResult; // Result of the planner
    ik_stats_.clear(); // IK diagnostics for this trajectory (filled only if enabled)

    // Clamp theta_sdf to minimum goal magnitude to avoid potential numerical issues
    const Eigen::VectorXd theta_sdf_clamped = affordance_util::clamp_to_magnitude_minimum(theta_sdf, goal_min_);

    // Extract affordance goal
    const double theta_adf = theta_sdf_clamped.tail(1)(0);

    //**Alg1:L1: Define affordance step, deltatheta_a
    const double deltatheta_a = theta_adf / (stepper_max_itr_m - 1);

    //** Alg1:L2: Determine relevant matrix and vector sizes based on task_offset_tau
    nof_pjoints_ = slist.cols() - task_offset_tau;
    nof_sjoints_ = task_offset_tau;

    /// Compute the elementwise error tolerance for seconday joint goals
    theta_s_tol_ = theta_sdf_clamped;
    theta_s_tol_.tail(1)(0) = deltatheta_a;
    theta_s_tol_ = (accuracy_ * theta_s_tol_).cwiseAbs();

    //**Alg1:L3 and Alg1:L2: Set start guesses and step goal
    Eigen::VectorXd theta_sg = Eigen::VectorXd::Zero(nof_sjoints_);
    Eigen::VectorXd theta_pg = Eigen::VectorXd::Zero(nof_pjoints_);
    Eigen::VectorXd theta_sd = theta_sdf_clamped; // We set the affordance goal in the loop in reference to the start state
    theta_sd.tail(1).setConstant(0);      // start affordance at 0 but gripper orientation as specified

    //**Alg1:L4: Compute no. of iterations, stepper_max_itr_m to final goal: Passed in as planner config

    //**Alg1:L5: Initialize loop counter, loop_counter_k; success counter, success_counter_s
    int loop_counter_k = 0;
    int success_counter_s = 0;

    while (loop_counter_k < (stepper_max_itr_m - 1) && !st.stop_requested()) //**Alg1:L6
    {
        loop_counter_k = loop_counter_k + 1; //**Alg1:L7:

        //**Alg1:L8: Update aff step goal:
        // Set the affordance step goal as aff_step away from the current pose. Affordance is the last element of
        // theta_sd
        theta_sd(nof_sjoints_ - 1) = theta_sd(nof_sjoints_ - 1) - deltatheta_a;

        //**Alg1:L13: Call Algorithm 2 with args, theta_sd, theta_pg, theta_sg, slist
        std::optional<Eigen::VectorXd> ik_result = this->call_cc_ik_solver(slist, theta_pg, theta_sg, theta_sd, st);

        if (ik_result.has_value()) //**Alg1:L14
        {
            //**Alg1:L15: Record solution, theta_p, theta_sg
            const Eigen::VectorXd &traj_point = ik_result.value();
            plannerResult.joint_trajectory.push_back(traj_point); // recorded as a point in the trajectory solution

            //**Alg1:L16 Update guesses, theta_pg, theta_sg
            theta_sg = traj_point.tail(nof_sjoints_);
            theta_pg = traj_point.head(nof_pjoints_);

            success_counter_s = success_counter_s + 1; //**Alg1:L17
        }                                              //**Alg1:L18

    } //**Alg1:L19

    // Capture the planning time
    auto end_time = std::chrono::high_resolution_clock::now();
    plannerResult.planning_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);

    // Set planning result
    if (!plannerResult.joint_trajectory.empty())
    {
        plannerResult.success = true;

        if (loop_counter_k == success_counter_s)
        {
            plannerResult.trajectory_description = TrajectoryDescription::FULL;
        }
        else
        {
            plannerResult.trajectory_description = TrajectoryDescription::PARTIAL;
        }
    }
    else
    {
        plannerResult.success = false;
        plannerResult.trajectory_description = TrajectoryDescription::UNSET;
    }

    // Indicate if DLS was used
    plannerResult.update_trail = dls_flag_ ? "dls and " : plannerResult.update_trail;

    plannerResult.ik_stats = ik_stats_; // empty unless IK diagnostics are enabled
    if (record_ik_stats_)
    {
        plannerResult.ik_slist = slist;
    }
    return plannerResult;
}

PlannerResult CcAffordancePlanner::generate_affordance_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                                               const Eigen::VectorXd &theta_sdf,
                                                                               const size_t &task_offset_tau,
                                                                               const int &stepper_max_itr_m)
{

    auto start_time = std::chrono::high_resolution_clock::now(); // Monitor clock to track planning time

    PlannerResult plannerResult; // Result of the planner
    ik_stats_.clear(); // IK diagnostics for this trajectory (filled only if enabled)

    // Clamp theta_sdf to minimum goal magnitude to avoid potential numerical issues
    const Eigen::VectorXd theta_sdf_clamped = affordance_util::clamp_to_magnitude_minimum(theta_sdf, goal_min_);

    // Extract affordance goal
    const double theta_adf = theta_sdf_clamped.tail(1)(0);

    //**Alg1:L1: Define affordance step, deltatheta_a
    const double deltatheta_a = theta_adf / (stepper_max_itr_m - 1);

    //** Alg1:L2: Determine relevant matrix and vector sizes based on task_offset_tau
    nof_pjoints_ = slist.cols() - task_offset_tau;
    nof_sjoints_ = task_offset_tau;

    /// Compute the elementwise error tolerance for seconday joint goals
    theta_s_tol_ = theta_sdf_clamped;
    theta_s_tol_.tail(1)(0) = deltatheta_a;
    theta_s_tol_ = (accuracy_ * theta_s_tol_).cwiseAbs();

    //**Alg1:L3 and Alg1:L2: Set start guesses and step goal
    Eigen::VectorXd theta_sg = Eigen::VectorXd::Zero(nof_sjoints_);
    Eigen::VectorXd theta_pg = Eigen::VectorXd::Zero(nof_pjoints_);
    Eigen::VectorXd theta_sd = theta_sdf_clamped; // We set the affordance goal in the loop in reference to the start state
    theta_sd.tail(1).setConstant(0);      // start affordance at 0 but gripper orientation as specified

    //**Alg1:L4: Compute no. of iterations, stepper_max_itr_m to final goal: Passed in as planner config

    //**Alg1:L5: Initialize loop counter, loop_counter_k; success counter, success_counter_s
    int loop_counter_k = 0;
    int success_counter_s = 0;

    while (loop_counter_k < (stepper_max_itr_m - 1)) //**Alg1:L6
    {

        loop_counter_k = loop_counter_k + 1; //**Alg1:L7:

        //**Alg1:L8: Update aff step goal:
        // Set the affordance step goal as aff_step away from the current pose. Affordance is the last element of
        // theta_sd
        theta_sd(nof_sjoints_ - 1) = theta_sd(nof_sjoints_ - 1) - deltatheta_a;

        //**Alg1:L13: Call Algorithm 2 with args, theta_sd, theta_pg, theta_sg, slist
        std::optional<Eigen::VectorXd> ik_result = this->call_cc_ik_solver(slist, theta_pg, theta_sg, theta_sd);

        if (ik_result.has_value()) //**Alg1:L14
        {
            //**Alg1:L15: Record solution, theta_p, theta_sg
            const Eigen::VectorXd &traj_point = ik_result.value();
            plannerResult.joint_trajectory.push_back(traj_point); // recorded as a point in the trajectory solution

            //**Alg1:L16 Update guesses, theta_pg, theta_sg
            theta_sg = traj_point.tail(nof_sjoints_);
            theta_pg = traj_point.head(nof_pjoints_);

            success_counter_s = success_counter_s + 1; //**Alg1:L17
        }                                              //**Alg1:L18

    } //**Alg1:L19

    // Capture the planning time
    auto end_time = std::chrono::high_resolution_clock::now();
    plannerResult.planning_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);

    // Set planning result
    if (!plannerResult.joint_trajectory.empty())
    {
        plannerResult.success = true;

        if (loop_counter_k == success_counter_s)
        {
            plannerResult.trajectory_description = TrajectoryDescription::FULL;
        }
        else
        {
            plannerResult.trajectory_description = TrajectoryDescription::PARTIAL;
        }
    }
    else
    {
        plannerResult.success = false;
        plannerResult.trajectory_description = TrajectoryDescription::UNSET;
    }

    // Indicate if DLS was used
    plannerResult.update_trail = dls_flag_ ? "dls and " : plannerResult.update_trail;

    plannerResult.ik_stats = ik_stats_; // empty unless IK diagnostics are enabled
    if (record_ik_stats_)
    {
        plannerResult.ik_slist = slist;
    }
    return plannerResult;
}

std::optional<Eigen::VectorXd> CcAffordancePlanner::call_cc_ik_solver(const Eigen::MatrixXd &slist,
                                                                      const Eigen::VectorXd &theta_pg,
                                                                      const Eigen::VectorXd &theta_sg,
                                                                      const Eigen::VectorXd &theta_sd,
                                                                      std::stop_token st)
{
    if (ik_formulation_ == IkFormulation::LOOP_CLOSURE)
    {
        return this->solve_loop_closure(slist, theta_pg, theta_sd, st);
    }


    /* Eigen resizings */
    Eigen::VectorXd thetalist; // helper variable holding theta_p, theta_s
    thetalist.conservativeResize(slist.cols());

    //**Alg2:L1: Set max. no. of iterations, max_itr_l_, and error thresholds, p_task_err_threshold_eps_s,
    // eps_r_: Defined as class public variables

    //** Alg2:L2: Set dt as small time increment
    const double dt = 1e-2; // time step to compute joint velocities

    // Alg2:L3: Capture guesses
    Eigen::VectorXd theta_p = theta_pg;
    Eigen::VectorXd theta_s = theta_sg;

    Eigen::VectorXd oldtheta_p =
        Eigen::VectorXd::Zero(nof_pjoints_); // capture theta_p to compute joint velocities below for Alg2:L8

    //**Alg2:L4: Initialize loop counter, loop_counter_i
    int loop_counter_i = 0;

    //**Alg2:L5: Start closure error at 0
    Eigen::VectorXd rho = Eigen::VectorXd::Zero(twist_length_); // twist length is 6

    // Check error
    Eigen::VectorXd theta_s_err = (theta_sd - theta_s).cwiseAbs(); // secondary joint goal error

    bool err = ((theta_s_err.array() > theta_s_tol_.array()).any() || rho.head(3).norm() > eps_rw_ ||
                rho.tail(3).norm() > eps_rv_);

    // IK diagnostics (only when enabled; read-only, does not affect the solve)
    const auto ik_start_time = std::chrono::high_resolution_clock::now();
    std::vector<IkIterationStats> ik_history;
    if (record_ik_history_)
    {
        Eigen::VectorXd thetalist_start(slist.cols());
        thetalist_start << theta_p, theta_s;
        const Eigen::VectorXd rho_start = closure_error(slist, thetalist_start);
        ik_history.push_back(
            {0, rho_start.head(3).norm(), rho_start.tail(3).norm(), theta_s_err.maxCoeff(), 0.0});
    }

    while (err && loop_counter_i < max_itr_l_ && !st.stop_requested()) //**Alg2:L6
    {
        loop_counter_i = loop_counter_i + 1; //**Alg2:L7

        //**Alg2:L8: Compute Np, Ns as screw-based Jacobians
        thetalist << theta_p, theta_s;
        Eigen::MatrixXd jac = affordance_util::JacobianSpace(slist, thetalist);
        Eigen::MatrixXd Np = jac.leftCols(nof_pjoints_);
        Eigen::MatrixXd Ns = jac.rightCols(nof_sjoints_);

        //**Alg2:L9: Compute theta_pdot using Eqn. 23
        Eigen::MatrixXd theta_pdot = (theta_p - oldtheta_p) / dt;

        //**Alg2:L10: Compute N using Eqn. 22
        Eigen::MatrixXd pinv_Ns; // pseudo-inverse of Ns
        pinv_Ns = Ns.completeOrthogonalDecomposition().pseudoInverse();
        Eigen::MatrixXd pinv_theta_pdot; // pseudo-inverse of theta_pdot
        pinv_theta_pdot = theta_pdot.completeOrthogonalDecomposition().pseudoInverse();

        Eigen::MatrixXd N = -pinv_Ns * (Np + rho * pinv_theta_pdot);

        oldtheta_p = theta_p; // capture theta_p to compute joint velocities below for Alg2:L8

        // Update theta_p using Newton-Raphson
        this->update_theta_p(theta_p, theta_sd, theta_s, N); // returned by reference

        //**Alg2:L12: Call Algorithm 3 with args, theta_s, theta_p, slist, Np, Ns
        this->adjust_for_closure_error(slist, Np, Ns, theta_p, theta_s,
                                       rho); // theta_s and theta_p returned by reference

        // Check error
        theta_s_err = (theta_sd - theta_s).cwiseAbs(); // secondary joint goal error
        err = ((theta_s_err.array() > theta_s_tol_.array()).any() || rho.head(3).norm() > eps_rw_ ||
               rho.tail(3).norm() > eps_rv_);

        if (record_ik_history_)
        {
            ik_history.push_back({loop_counter_i, rho.head(3).norm(), rho.tail(3).norm(), theta_s_err.maxCoeff(),
                                  (theta_p - oldtheta_p).norm()});
        }

    } //**Alg2:L13

    if (record_ik_stats_)
    {
        Eigen::VectorXd ik_solution(slist.cols());
        ik_solution << theta_p, theta_s;
        this->record_ik_solve_(loop_counter_i, rho, theta_s_err.maxCoeff(), !err, ik_start_time,
                               std::move(ik_history), ik_solution);
    }

    if (!err) //**Alg2:L14
    {
        thetalist << theta_p, theta_s; // return thetalist corrected by closure_error_optimizer
        return thetalist;              //** Alg2:L15
    }
    else
    {
        return std::nullopt; //** Alg2:L15 // Represents no value (similar to nullptr for pointers)
    }
}

std::optional<Eigen::VectorXd> CcAffordancePlanner::call_cc_ik_solver(const Eigen::MatrixXd &slist,
                                                                      const Eigen::VectorXd &theta_pg,
                                                                      const Eigen::VectorXd &theta_sg,
                                                                      const Eigen::VectorXd &theta_sd)
{
    if (ik_formulation_ == IkFormulation::LOOP_CLOSURE)
    {
        return this->solve_loop_closure(slist, theta_pg, theta_sd, std::stop_token{});
    }


    /* Eigen resizings */
    Eigen::VectorXd thetalist; // helper variable holding theta_p, theta_s
    thetalist.conservativeResize(slist.cols());

    //**Alg2:L1: Set max. no. of iterations, p_max_itr_l, and error thresholds, p_task_err_threshold_eps_s,
    // p_closure_err_threshold_eps_r: Defined as class public variables

    //** Alg2:L2: Set dt as small time increment
    const double dt = 1e-2; // time step to compute joint velocities

    // Alg2:L3: Capture guesses
    Eigen::VectorXd theta_p = theta_pg;
    Eigen::VectorXd theta_s = theta_sg;

    Eigen::VectorXd oldtheta_p =
        Eigen::VectorXd::Zero(nof_pjoints_); // capture theta_p to compute joint velocities below for Alg2:L8

    //**Alg2:L4: Initialize loop counter, loop_counter_i
    int loop_counter_i = 0;

    //**Alg2:L5: Start closure error at 0
    Eigen::VectorXd rho = Eigen::VectorXd::Zero(twist_length_); // twist length is 6

    // Check error
    Eigen::VectorXd theta_s_err = (theta_sd - theta_s).cwiseAbs(); // secondary joint goal error

    bool err = ((theta_s_err.array() > theta_s_tol_.array()).any() || rho.head(3).norm() > eps_rw_ ||
                rho.tail(3).norm() > eps_rv_);

    // IK diagnostics (only when enabled; read-only, does not affect the solve)
    const auto ik_start_time = std::chrono::high_resolution_clock::now();
    std::vector<IkIterationStats> ik_history;
    if (record_ik_history_)
    {
        Eigen::VectorXd thetalist_start(slist.cols());
        thetalist_start << theta_p, theta_s;
        const Eigen::VectorXd rho_start = closure_error(slist, thetalist_start);
        ik_history.push_back(
            {0, rho_start.head(3).norm(), rho_start.tail(3).norm(), theta_s_err.maxCoeff(), 0.0});
    }

    while (err && loop_counter_i < max_itr_l_) //**Alg2:L6
    {
        loop_counter_i = loop_counter_i + 1; //**Alg2:L7

        //**Alg2:L8: Compute Np, Ns as screw-based Jacobians
        thetalist << theta_p, theta_s;
        Eigen::MatrixXd jac = affordance_util::JacobianSpace(slist, thetalist);
        Eigen::MatrixXd Np = jac.leftCols(nof_pjoints_);
        Eigen::MatrixXd Ns = jac.rightCols(nof_sjoints_);

        //**Alg2:L9: Compute theta_pdot using Eqn. 23
        Eigen::MatrixXd theta_pdot = (theta_p - oldtheta_p) / dt;

        //**Alg2:L10: Compute N using Eqn. 22
        Eigen::MatrixXd pinv_Ns; // pseudo-inverse of Ns
        pinv_Ns = Ns.completeOrthogonalDecomposition().pseudoInverse();
        Eigen::MatrixXd pinv_theta_pdot; // pseudo-inverse of theta_pdot
        pinv_theta_pdot = theta_pdot.completeOrthogonalDecomposition().pseudoInverse();

        Eigen::MatrixXd N = -pinv_Ns * (Np + rho * pinv_theta_pdot);

        oldtheta_p = theta_p; // capture theta_p to compute joint velocities below for Alg2:L8

        // Update theta_p using Newton-Raphson
        this->update_theta_p(theta_p, theta_sd, theta_s, N); // returned by reference

        //**Alg2:L12: Call Algorithm 3 with args, theta_s, theta_p, slist, Np, Ns
        this->adjust_for_closure_error(slist, Np, Ns, theta_p, theta_s,
                                       rho); // theta_s and theta_p returned by reference

        // Check error
        theta_s_err = (theta_sd - theta_s).cwiseAbs(); // secondary joint goal error
        err = ((theta_s_err.array() > theta_s_tol_.array()).any() || rho.head(3).norm() > eps_rw_ ||
               rho.tail(3).norm() > eps_rv_);

        if (record_ik_history_)
        {
            ik_history.push_back({loop_counter_i, rho.head(3).norm(), rho.tail(3).norm(), theta_s_err.maxCoeff(),
                                  (theta_p - oldtheta_p).norm()});
        }

    } //**Alg2:L13

    if (record_ik_stats_)
    {
        Eigen::VectorXd ik_solution(slist.cols());
        ik_solution << theta_p, theta_s;
        this->record_ik_solve_(loop_counter_i, rho, theta_s_err.maxCoeff(), !err, ik_start_time,
                               std::move(ik_history), ik_solution);
    }

    if (!err) //**Alg2:L14
    {
        thetalist << theta_p, theta_s; // return thetalist corrected by closure_error_optimizer
        return thetalist;              //** Alg2:L15
    }
    else
    {
        return std::nullopt; //** Alg2:L15 // Represents no value (similar to nullptr for pointers)
    }
}

void CcAffordancePlanner::adjust_for_closure_error(
    const Eigen::MatrixXd &slist, const Eigen::MatrixXd &Np, const Eigen::MatrixXd &Ns, Eigen::VectorXd &theta_p,
    Eigen::VectorXd &theta_s, Eigen::VectorXd &rho) //**Alg3:L5 // theta_s and theta_p returned by reference
{

    /* Eigen resizings */
    Eigen::VectorXd thetalist;
    thetalist.conservativeResize(slist.cols()); // helper variable holding theta_p, theta_s

    //**Alg3:L1: Compute forward kinematics to chain's end link, Tse
    const Eigen::Matrix4d des_endlink_htm_ = Eigen::Matrix4d::Identity(); // Desired HTM for the end link
    thetalist << theta_p, theta_s;
    Eigen::Matrix4d Tse =
        affordance_util::FKinSpace(des_endlink_htm_, slist, thetalist); // HTM of actual end of ground link

    //**Alg3:L2: Compute closure error
    rho =
        /* Eigen::Matrix<double, twist_length_, 1> rho = */
        affordance_util::Adjoint(Tse) *
        affordance_util::se3ToVec(affordance_util::MatrixLog6(affordance_util::TransInv(Tse)));

    //**Alg3:L3: Adjust joint angles for closure error
    Eigen::MatrixXd Nc(Np.rows(), Np.cols() + Ns.cols());
    Nc << Np, Ns; // Combine Np and Ns horizontally
    Eigen::MatrixXd pinv_Nc;
    pinv_Nc = Nc.completeOrthogonalDecomposition().pseudoInverse(); // pseudo-inverse of N
    const Eigen::VectorXd delta_theta = pinv_Nc * rho;              // correction differential

    // Correct the joint angles
    theta_p = theta_p + delta_theta.head(nof_pjoints_);
    theta_s = theta_s + delta_theta.tail(nof_sjoints_);

    // Compute final error
    thetalist << theta_p, theta_s;
    Tse = affordance_util::FKinSpace(des_endlink_htm_, slist, thetalist);
    rho = affordance_util::Adjoint(Tse) *
          affordance_util::se3ToVec(affordance_util::MatrixLog6(affordance_util::TransInv(Tse)));
}

//------------------------------------------------------------------------------------------------------------------
// LOOP_CLOSURE formulation of the closed-chain IK
//
// The secondary joints (affordance and any controlled EE orientation joints) are pinned at their goals,
// theta_s = theta_sd, and Newton-Raphson is applied directly to the loop-closure equations rho(theta_p; theta_sd) = 0
// for the primary joints. With the inverse update method the step is theta_p <- theta_p + Np^+ rho, which converges
// quadratically since Np has full row rank at non-singular closed-chain configurations. The minimum-norm step keeps
// the solution close to the initial guess. With the transpose update method the step is alpha * Np^T rho, with
// alpha the gain that minimizes the linearized closure error (Buss, 2004). Each step is capped in size. With the
// inverse method, a step that does not reduce the closure error is replaced by a damped least-squares step, which
// moves the joints off singular configurations where the Newton step cannot make progress. The transpose step weights
// each singular direction by its singular value, so it is not amplified near singularities and is taken as is.
//
// With ClosureDamping::ADAPTIVE, the inverse method instead damps every step taken where the smallest singular value of
// Np is below a threshold, more the closer it is to zero (standard adaptive damping), and has no fallback.
//------------------------------------------------------------------------------------------------------------------
namespace
{
// Max primary joint step norm per iteration, rad (or m for prismatic joints). Keeps a poorly conditioned step from
// jumping to a distant solution branch. Near the solution, steps are far smaller than this.
constexpr double max_closure_step = 0.2;

// Closure-error twist of the closed chain in the space frame
Eigen::VectorXd closure_error(const Eigen::MatrixXd &slist, const Eigen::VectorXd &thetalist)
{
    const Eigen::Matrix4d des_endlink_htm = Eigen::Matrix4d::Identity(); // desired HTM for the end link
    const Eigen::Matrix4d Tse = affordance_util::FKinSpace(des_endlink_htm, slist, thetalist);
    return affordance_util::Adjoint(Tse) *
           affordance_util::se3ToVec(affordance_util::MatrixLog6(affordance_util::TransInv(Tse)));
}
} // namespace

Eigen::VectorXd CcAffordancePlannerInverse::compute_closure_step(const Eigen::MatrixXd &Np, const Eigen::VectorXd &rho)
{
    if (closure_damping_ == ClosureDamping::ADAPTIVE)
    {
        // Damped least squares from the eigendecomposition Np * Np^T = V * diag(w) * V^T, whose eigenvalues w are the
        // squared singular values of Np in increasing order. The damping depends on the smallest one alone, not on the
        // closure error.
        using Matrix6d = Eigen::Matrix<double, twist_length_, twist_length_>;
        using Vector6d = Eigen::Matrix<double, twist_length_, 1>;
        const Matrix6d NNt = Np * Np.transpose();
        const Eigen::SelfAdjointEigenSolver<Matrix6d> eig(NNt);
        const Vector6d w = eig.eigenvalues().cwiseMax(0.0);
        const double ratio_sq = w[0] / (damping_threshold_ * damping_threshold_);
        double damping_sq = 0.0;
        if (ratio_sq < 1.0)
        {
            dls_flag_ = true;
            damping_sq = (1.0 - ratio_sq) * max_damping_ * max_damping_;
        }
        const Vector6d projected = eig.eigenvectors().transpose() * rho;
        return Np.transpose() * (eig.eigenvectors() * projected.cwiseQuotient((w.array() + damping_sq).matrix()));
    }

    // Newton step (minimum-norm, rank-revealing pseudoinverse)
    return Np.completeOrthogonalDecomposition().pseudoInverse() * rho;
}

std::optional<Eigen::VectorXd> CcAffordancePlannerInverse::compute_fallback_closure_step(const Eigen::MatrixXd &Np,
                                                                                        const Eigen::VectorXd &rho)
{
    if (closure_damping_ == ClosureDamping::ADAPTIVE)
    {
        return std::nullopt; // The step is already damped where Np is poorly conditioned
    }

    // Damped least squares
    constexpr double dls_lambda = 1e-2;
    dls_flag_ = true;
    const Eigen::MatrixXd NNt = Np * Np.transpose();
    const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(NNt.rows(), NNt.cols());
    return Eigen::VectorXd(Np.transpose() *
                           (NNt + dls_lambda * dls_lambda * I).completeOrthogonalDecomposition().solve(rho));
}

Eigen::VectorXd CcAffordancePlannerTranspose::compute_closure_step(const Eigen::MatrixXd &Np,
                                                                   const Eigen::VectorXd &rho)
{
    const Eigen::VectorXd step = Np.transpose() * rho;
    const Eigen::VectorXd NNt_rho = Np * step;
    const double denom = NNt_rho.squaredNorm();
    return denom > 0.0 ? (rho.dot(NNt_rho) / denom) * step : step;
}

std::optional<Eigen::VectorXd> CcAffordancePlannerTranspose::compute_fallback_closure_step(
    [[maybe_unused]] const Eigen::MatrixXd &Np, [[maybe_unused]] const Eigen::VectorXd &rho)
{
    // No fallback: the transpose step is not amplified near singularities, so it is always taken
    return std::nullopt;
}

std::optional<Eigen::VectorXd> CcAffordancePlanner::solve_loop_closure(const Eigen::MatrixXd &slist,
                                                                       const Eigen::VectorXd &theta_pg,
                                                                       const Eigen::VectorXd &theta_sd,
                                                                       std::stop_token st)
{
    Eigen::VectorXd thetalist(slist.cols()); // helper variable holding theta_p, theta_s
    Eigen::VectorXd theta_p = theta_pg;
    thetalist << theta_p, theta_sd;

    // Closure error at the starting point
    Eigen::VectorXd rho = closure_error(slist, thetalist);
    bool err = rho.head(3).norm() > eps_rw_ || rho.tail(3).norm() > eps_rv_;

    // IK diagnostics (only when enabled; read-only, does not affect the solve)
    const auto ik_start_time = std::chrono::high_resolution_clock::now();
    std::vector<IkIterationStats> ik_history;
    if (record_ik_history_)
    {
        ik_history.push_back({0, rho.head(3).norm(), rho.tail(3).norm(), 0.0, 0.0}); // theta_s pinned: error 0
    }

    int loop_counter_i = 0;
    while (err && loop_counter_i < max_itr_l_ && !st.stop_requested())
    {
        loop_counter_i = loop_counter_i + 1;

        // Primary network matrix at the current configuration
        const Eigen::MatrixXd Np = affordance_util::JacobianSpace(slist, thetalist).leftCols(nof_pjoints_);

        // Newton step on the closure equations, capped in size
        auto capped = [](Eigen::VectorXd step) {
            const double step_norm = step.norm();
            if (step_norm > max_closure_step)
            {
                step *= max_closure_step / step_norm;
            }
            return step;
        };
        Eigen::VectorXd delta_theta_p = capped(this->compute_closure_step(Np, rho));
        Eigen::VectorXd trial(slist.cols());
        trial << theta_p + delta_theta_p, theta_sd;
        Eigen::VectorXd rho_trial = closure_error(slist, trial);

        // If the step does not reduce the closure error, take the fallback step instead (if the method has one)
        if (rho_trial.norm() >= rho.norm())
        {
            if (const auto fallback = this->compute_fallback_closure_step(Np, rho))
            {
                delta_theta_p = capped(*fallback);
                trial << theta_p + delta_theta_p, theta_sd;
                rho_trial = closure_error(slist, trial);
            }
        }

        // Update joints and closure error
        theta_p += delta_theta_p;
        thetalist = trial;
        rho = rho_trial;
        err = rho.head(3).norm() > eps_rw_ || rho.tail(3).norm() > eps_rv_;

        if (record_ik_history_)
        {
            ik_history.push_back({loop_counter_i, rho.head(3).norm(), rho.tail(3).norm(), 0.0, delta_theta_p.norm()});
        }
    }

    if (record_ik_stats_)
    {
        this->record_ik_solve_(loop_counter_i, rho, 0.0, !err, ik_start_time, std::move(ik_history), thetalist);
    }

    if (!err)
    {
        return thetalist;
    }
    return std::nullopt; // no solution found within max_itr_l_
}

void CcAffordancePlanner::record_ik_solve_(const int iterations, const Eigen::VectorXd &rho, const double theta_s_err,
                                           const bool converged,
                                           const std::chrono::high_resolution_clock::time_point &start_time,
                                           std::vector<IkIterationStats> history,
                                           const Eigen::VectorXd &solution)
{
    IkSolveStats stats;
    stats.iterations = iterations;
    stats.closure_err_ang = rho.head(3).norm();
    stats.closure_err_lin = rho.tail(3).norm();
    stats.theta_s_err = theta_s_err;
    stats.converged = converged;
    stats.solve_time = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start_time);
    stats.history = std::move(history);
    stats.solution = solution;
    ik_stats_.push_back(std::move(stats));
}

} // namespace cc_affordance_planner
