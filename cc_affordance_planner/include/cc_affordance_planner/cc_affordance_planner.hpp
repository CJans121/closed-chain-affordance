///////////////////////////////////////////////////////////////////////////////
//      Title     : cc_affordance_planner.hpp
//      Project   : cc_affordance_planner
//      Created   : Fall 2023
//      Author    : Janak Panthi (Crasun Jans)
///////////////////////////////////////////////////////////////////////////////

#ifndef CC_AFFORDANCE_PLANNER
#define CC_AFFORDANCE_PLANNER

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <affordance_util/affordance_util.hpp>
#include <chrono>
#include <optional>
#include <vector>
#include <thread>

namespace cc_affordance_planner
{

/**
* @brief Enum describing common ee orientation constraints
*/
enum class EeOrientationConstraint 
{
    PRESERVE,
    DEFAULT
};

/**
 * @brief Enum describing various planning types that the closed-chain affordance planner offers
 */
enum class PlanningType
{
    APPROACH,
    AFFORDANCE,
    EE_ORIENTATION_ONLY,
    CARTESIAN_GOAL
};

/**
 * @brief Enum describing various motion types that the closed-chain affordance model offers
 */
enum class MotionType
{
    APPROACH,
    AFFORDANCE,
};

/**
 * @brief Struct describing the goals for the Closed-chain affordance planner in terms of affordance state, ee
 * orientation state, canonical_pose, and gripper state.
 */
struct Goal
{

    double affordance = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd ee_orientation;
    Eigen::Matrix4d canonical_pose;
    double gripper = std::numeric_limits<double>::quiet_NaN();
};

/**
 * @brief Struct describing a task for the Closed-Chain Affordance planner in terms of affordance info, goal state,
 * trajectory density, motion type, virtual screw order, canonical pose, and gripper goal type.
 */
struct TaskDescription
{

    affordance_util::ScrewInfo affordance_info;
    Goal goal;
    int trajectory_density = 10;
    double approach_gamma = 1.0; // m/rad, weighs rotational motion relative to translational motion along the approach trajectory
    MotionType motion_type = MotionType::AFFORDANCE;
    affordance_util::VirtualScrewOrder vir_screw_order = affordance_util::VirtualScrewOrder::XYZ;
    affordance_util::GripperGoalType gripper_goal_type = affordance_util::GripperGoalType::CONSTANT;
    EeOrientationConstraint ee_orientation_constraint = EeOrientationConstraint::DEFAULT;
    affordance_util::ScrewInfoFrom affordance_info_from; // Get affordance info from specified method
    affordance_util::PoseFrom canonical_pose_from; // Get canonical pose from specified method

    /**
     * @brief Given a planning type, constructs a cca task description with necessary parameters. This constructor is
     * especially useful for CARTESIAN_GOAL and EE_ORIENTATION_ONLY planning, which are special cases of APPROACH and
     * AFFORDANCE motions respectively.
     *
     * @param task_type cc_affordance_planner::PlanningType indicating what type of planning is intended.
     */
    explicit TaskDescription(const PlanningType &planningType);

    /**
     * @brief Default constructor for cca task description
     */
    TaskDescription() = default;
};

/**
 * @brief Enum qualitatively describing a trajectory length as FULL, PARTIAL, or UNSET
 */
enum class TrajectoryDescription
{
    FULL,
    PARTIAL,
    UNSET
};

/**
 * @brief Enum representing update methods for the closed-chain affordance planner
 */
enum class UpdateMethod
{
    INVERSE,
    TRANSPOSE,
    BEST
};

/**
 * @brief Enum representing the closed-chain inverse kinematics formulation. PROJECTION is the formulation from the CCA
 * paper: a Newton-Raphson step on the secondary-joint error through the projected network matrix N, followed by a
 * closure-error correction on all joints. LOOP_CLOSURE pins the secondary joints at their goals and applies
 * Newton-Raphson directly to the loop-closure equations for the primary joints. The UpdateMethod (inverse or transpose)
 * applies to either formulation.
 */
enum class IkFormulation
{
    PROJECTION,
    LOOP_CLOSURE
};

/**
 * @brief Designed to contain the result of the Closed-chain Affordance planner with fields:
 * success indicating success; trajectory_description indicating full or partial trajectory with values, "FULL",
 * "PARTIAL", or "UNSET"; joint_trajectory representing the joint trajectory; planning_time representing time taken for
 * planning in microseconds; update_method indicating the type of update scheme used, for instance "inverse",
 * "inverse with dls", and "transpose"; includes_gripper_trajectory indicating whether the result includes gripper
 * trajectory; and task_description representing the task description used for planning.
 */
struct PlannerResult
{
    bool success = false;
    TrajectoryDescription trajectory_description;
    std::vector<Eigen::VectorXd> joint_trajectory;
    std::chrono::microseconds planning_time;
    UpdateMethod update_method;
    std::string update_trail = "";
    bool includes_gripper_trajectory = false;
    TaskDescription task_description;
};

/**
 * @brief Designed to contain the configuration settings for the Closed-chain Affordance planner with fields:
 * accuracy indicating the accuracy of the planner as percentage; closure_err_threshold indicating the threshold for the
 * closed-chain closure error; and ik_max_itr indicating the maximum interations for the closed-chain IK solver.
 */
struct PlannerConfig
{
    double accuracy = 10.0 / 100.0;
    double closure_err_threshold_ang = 1e-4;
    double closure_err_threshold_lin = 1e-5;
    int ik_max_itr = 200;
    UpdateMethod update_method = UpdateMethod::BEST;
    IkFormulation ik_formulation = IkFormulation::PROJECTION;
};

/**
 * @brief Parameters for a single closed-chain IK step: cond_threshold is the condition number of the Jacobian above
 * which DLS is used and lambda the DLS damping factor (inverse method); adaptive_gain scales the transpose step with
 * the gain that minimizes the linearized residual (transpose method).
 */
struct StepParams
{
    double cond_threshold;
    double lambda;
    bool adaptive_gain;
};

/**
 * @brief Base Class for the Closed-Chain Affordance Planner
 */
class CcAffordancePlanner
{
  public:
    // Constructor
    explicit CcAffordancePlanner(const PlannerConfig &plannerConfig = PlannerConfig());

    // Methods
    /**
     * @brief After setting the planner parameters described in the class documentation, call this function to generate
     * the differential joint trajectory to execute a given approach motion.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws representing all joints of the closed-chain model,
     * i.e. robot joints, virtual ee joint, affordance joint
     * @param theta_sdf Eigen::VectorXd containing secondary joint angle goals including EE orientation and affordance
     * such that the affordance goal is the end element.
     * @param task_offset_tau A numeric parameter indicating the length of the secondary joint vector.
     * The value 1 implies only affordance control, 2 represents affordance control
     * along with fixing the gripper x-axis, 3 involves fixing the gripper x and y axes,
     * and 4 involves fixing the gripper x, y, and z axes.
     * @param stepper_max_itr_m int denoting the density for the trajectory in terms of number of points
     *
     * @return Struct containing the result of the planning with fields: success indicating success;
     * traj_full_or_partial indicating full or partial trajectory with values, "Full", "Partial", or "Unset";
     * joint_trajectory representing the joint trajectory; and planning_time representing time taken for planning in
     * microseconds.
     */
    PlannerResult generate_approach_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                            const Eigen::VectorXd &theta_sdf,
                                                            const size_t &task_offset_tau,
                                                            const int &stepper_max_itr_m);

    /**
     * @brief After setting the planner parameters described in the class documentation, call this function to generate
     * the differential joint trajectory to execute a given approach motion.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws representing all joints of the closed-chain model,
     * i.e. robot joints, virtual ee joint, affordance joint
     * @param theta_sdf Eigen::VectorXd containing secondary joint angle goals including EE orientation and affordance
     * such that the affordance goal is the end element.
     * @param task_offset_tau A numeric parameter indicating the length of the secondary joint vector.
     * The value 1 implies only affordance control, 2 represents affordance control
     * along with fixing the gripper x-axis, 3 involves fixing the gripper x and y axes,
     * and 4 involves fixing the gripper x, y, and z axes.
     * @param stepper_max_itr_m int denoting the density for the trajectory in terms of number of points
     * @param st std::stop_token for cooperative interruption when multi-threading
     *
     * @return Struct containing the result of the planning with fields: success indicating success;
     * traj_full_or_partial indicating full or partial trajectory with values, "Full", "Partial", or "Unset";
     * joint_trajectory representing the joint trajectory; and planning_time representing time taken for planning in
     * microseconds.
     */
    PlannerResult generate_approach_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                            const Eigen::VectorXd &theta_sdf,
                                                            const size_t &task_offset_tau, const int &stepper_max_itr_m,
                                                            std::stop_token st);
    /**
     * @brief After setting the planner parameters described in the class documentation, call this function to generate
     * the differential joint trajectory to execute a given affordance.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws representing all joints of the closed-chain model,
     * i.e. robot joints, virtual ee joint, affordance joint
     * @param theta_sdf Eigen::VectorXd containing secondary joint angle goals including EE orientation and affordance
     * such that the affordance goal is the end element.
     * @param task_offset_tau A numeric parameter indicating the length of the secondary joint vector.
     * The value 1 implies only affordance control, 2 represents affordance control
     * along with fixing the gripper x-axis, 3 involves fixing the gripper x and y axes,
     * and 4 involves fixing the gripper x, y, and z axes.
     * @param stepper_max_itr_m int denoting the density for the trajectory in terms of number of points
     *
     * @return Struct containing the result of the planning with fields: success indicating success;
     * traj_full_or_partial indicating full or partial trajectory with values, "Full", "Partial", or "Unset";
     * joint_trajectory representing the joint trajectory; and planning_time representing time taken for planning in
     * microseconds.
     */
    PlannerResult generate_affordance_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                              const Eigen::VectorXd &theta_sdf,
                                                              const size_t &task_offset_tau,
                                                              const int &stepper_max_itr_m);

    /**
     * @brief After setting the planner parameters described in the class documentation, call this function to generate
     * the differential joint trajectory to execute a given affordance.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws representing all joints of the closed-chain model,
     * i.e. robot joints, virtual ee joint, affordance joint
     * @param theta_sdf Eigen::VectorXd containing secondary joint angle goals including EE orientation and affordance
     * such that the affordance goal is the end element.
     * @param task_offset_tau A numeric parameter indicating the length of the secondary joint vector.
     * The value 1 implies only affordance control, 2 represents affordance control
     * along with fixing the gripper x-axis, 3 involves fixing the gripper x and y axes,
     * and 4 involves fixing the gripper x, y, and z axes.
     * @param st std::stop_token for cooperative interruption when multi-threading
     *
     * @return Struct containing the result of the planning with fields: success indicating success;
     * traj_full_or_partial indicating full or partial trajectory with values, "Full", "Partial", or "Unset";
     * joint_trajectory representing the joint trajectory; and planning_time representing time taken for planning in
     * microseconds.
     */
    PlannerResult generate_affordance_motion_joint_trajectory(const Eigen::MatrixXd &slist,
                                                              const Eigen::VectorXd &theta_sdf,
                                                              const size_t &task_offset_tau,
                                                              const int &stepper_max_itr_m, std::stop_token st);

    /**
     * @brief Given a list of closed-chain Screws, initial primary and secondary joint guesses, and desired secondary
     * joint goals, computes the closed-chain inverse kinematics solution.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws of the closed-chain mechanism
     * @param theta_pg Eigen::VectorXd containing guesses for the primary joints
     * @param theta_sg Eigen::VectorXd containing guesses for the secondary joints
     * @param theta_sd Eigen::VectorXd containing goals for the secondary joints
     *
     * @return Eigen::VectorXd containing the inverse kinematics solution (including the exact secondary joint goals as
     * well)
     */
    std::optional<Eigen::VectorXd> call_cc_ik_solver(const Eigen::MatrixXd &slist, const Eigen::VectorXd &theta_pg,
                                                     const Eigen::VectorXd &theta_sg, const Eigen::VectorXd &theta_sd);

    /**
     * @brief Given a list of closed-chain Screws, initial primary and secondary joint guesses, and desired secondary
     * joint goals, computes the closed-chain inverse kinematics solution.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws of the closed-chain mechanism
     * @param theta_pg Eigen::VectorXd containing guesses for the primary joints
     * @param theta_sg Eigen::VectorXd containing guesses for the secondary joints
     * @param theta_sd Eigen::VectorXd containing goals for the secondary joints
     * @param st std::stop_token for cooperative interruption when multi-threading
     *
     * @return Eigen::VectorXd containing the inverse kinematics solution (including the exact secondary joint goals as
     * well)
     */
    std::optional<Eigen::VectorXd> call_cc_ik_solver(const Eigen::MatrixXd &slist, const Eigen::VectorXd &theta_pg,
                                                     const Eigen::VectorXd &theta_sg, const Eigen::VectorXd &theta_sd,
                                                     std::stop_token st);

  protected:
    size_t nof_pjoints_;            // number of primary joints
    size_t nof_sjoints_;            // number of secondary joints
    double cond_N_threshold_ = 100; // condition number threshold for N to be considered singular
    bool dls_flag_ = false;         // flag indicating whether DLS method was used
    constexpr static double lambda_ = 1.1; // damping factor for the DLS method
    double cond_Np_threshold_ = 1e3;       // condition number threshold for Np to be considered singular (loop closure)
    constexpr static double lambda_closure_ = 1e-2;  // damping factor for the DLS method (loop closure)
    constexpr static double max_closure_step_ = 0.2; // max primary joint step norm per iteration (loop closure)
    constexpr static double goal_min_ = 1e-5; // minimum magnitude to clamp secondary goals to avoid numerical issues

  private:
    //--Planner config parameters
    double accuracy_; // accuracy of the secondary goals
    double eps_rw_;   // closure error threshold for angular part
    double eps_rv_;   // closure error threshold for linear part
    int max_itr_l_;   // max interations for IK solver
    IkFormulation ik_formulation_; // closed-chain IK formulation
    //--EOF Planner config parameters
    constexpr static size_t twist_length_ = 6; // length of a twist vector
    Eigen::VectorXd theta_s_tol_;              // IK tolerance for secondary joint goal vector

    /**
     * @brief Given a list of closed-chain screw axes, primary and secondary network matrices, and primary and secondary
     * joint angles, returns by reference joint angles corrected for closed-chain closure error.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws of the closed-chain mechanism
     * @param Np Eigen::MatrixXd representing primary network matrix
     * @param Ns Eigen::MatrixXd representing secondary network matrix
     * @param theta_p Eigen::VectorXd containing primary joint angles
     * @param theta_s Eigen::VectorXd containing secondary joint angles
     */
    void adjust_for_closure_error(const Eigen::MatrixXd &slist, const Eigen::MatrixXd &Np, const Eigen::MatrixXd &Ns,
                                  Eigen::VectorXd &theta_p, Eigen::VectorXd &theta_s, Eigen::VectorXd &rho);

    /**
     * @brief Given a list of closed-chain screw axes and joint angles, returns the closure-error twist of the closed
     * chain in the space frame.
     *
     * @param slist Eigen::MatrixXd containing as columns 6x1 Screws of the closed-chain mechanism
     * @param thetalist Eigen::VectorXd containing primary and secondary joint angles
     *
     * @return Eigen::VectorXd containing the 6x1 closure-error twist
     */
    Eigen::VectorXd compute_closure_error(const Eigen::MatrixXd &slist, const Eigen::VectorXd &thetalist);

    /**
     * @brief Closed-chain IK using the PROJECTION formulation (CCA paper, Algorithms 2 and 3).
     */
    std::optional<Eigen::VectorXd> solve_projection(const Eigen::MatrixXd &slist, const Eigen::VectorXd &theta_pg,
                                                    const Eigen::VectorXd &theta_sg, const Eigen::VectorXd &theta_sd,
                                                    std::stop_token st);

    /**
     * @brief Closed-chain IK using the LOOP_CLOSURE formulation: secondary joints pinned at theta_sd, Newton-Raphson on
     * the closure equations for the primary joints.
     */
    std::optional<Eigen::VectorXd> solve_loop_closure(const Eigen::MatrixXd &slist, const Eigen::VectorXd &theta_pg,
                                                      const Eigen::VectorXd &theta_sd, std::stop_token st);

    /**
     * @brief Given a Jacobian and a residual, returns the joint step that reduces the residual. This function must be
     * overriden in child class implementation.
     *
     * @param J Eigen::MatrixXd representing the Jacobian (N for PROJECTION, Np for LOOP_CLOSURE)
     * @param residual Eigen::VectorXd representing the residual (theta_sd - theta_s for PROJECTION, rho for
     * LOOP_CLOSURE)
     * @param params StepParams for the step
     *
     * @return Eigen::VectorXd containing the joint step
     */
    virtual Eigen::VectorXd compute_step(const Eigen::MatrixXd &J, const Eigen::VectorXd &residual,
                                         const StepParams &params) = 0;
};

/**
 * @brief Child class for the Closed-Chain Affordance Planner implementing the transpose method
 */
class CcAffordancePlannerTranspose : public CcAffordancePlanner
{
  public:
    explicit CcAffordancePlannerTranspose() : CcAffordancePlanner() {}
    explicit CcAffordancePlannerTranspose(const PlannerConfig &plannerConfig) : CcAffordancePlanner(plannerConfig) {}

  private:
    /**
     * @brief Returns the joint step alpha * J^T * residual (transpose method), with alpha = 1 or, if
     * params.adaptive_gain, the gain minimizing the linearized residual (Buss, 2004).
     */
    virtual Eigen::VectorXd compute_step(const Eigen::MatrixXd &J, const Eigen::VectorXd &residual,
                                         const StepParams &params) override;
};

/**
 * @brief Child class for the Closed-Chain Affordance Planner implementing the inverse method
 */
class CcAffordancePlannerInverse : public CcAffordancePlanner
{
  public:
    explicit CcAffordancePlannerInverse() : CcAffordancePlanner() {}
    explicit CcAffordancePlannerInverse(const PlannerConfig &plannerConfig) : CcAffordancePlanner(plannerConfig) {}

  private:
    /**
     * @brief Returns the joint step J^+ * residual (pseudoinverse method), or the DLS step if J is near-singular.
     */
    virtual Eigen::VectorXd compute_step(const Eigen::MatrixXd &J, const Eigen::VectorXd &residual,
                                         const StepParams &params) override;
};

} // namespace cc_affordance_planner
#endif // CC_AFFORDANCE_PLANNER
