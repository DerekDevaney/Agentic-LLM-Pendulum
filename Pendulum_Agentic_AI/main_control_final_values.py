import json
import re
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from openai import OpenAI


# --------------------------------------------------
# LOCAL OPEN-SOURCE LLM SETUP (0 Token Cost)
# --------------------------------------------------
client = OpenAI(
    base_url = "http://localhost:11434/v1",
    api_key = "ollama"  # Dummy API key for local server
)
MODEL_NAME = "qwen2.5-coder:7b"  # Local model choice

# --------------------------------------------------
# I AM MAKING MY OWN CONTROLLER
# --------------------------------------------------

g = 10
m = 1.5
L = 1
b = 0   # dampening factor

A = np.array([[0, 0],
              [-g / L * math.cos(0), -b / m / L**2]])
#A = np.array([[0, -b / m / L**2],
#              [0, -g / L / math.cos(0)]])
B = np.array([[0, 1 / m / L**2]])

# Q = [[theta_weight, 0],
#      [0, thdot_weight]]
Q = np.array([[1, 0],
              [0, 1]])
# R = [[torque_weight]]
R = np.array([[1]])

def my_controller(mass, length, g, theta, thdot):
    pass
    torque = 0



    # Matrix transpose: matrix.T
    # Matrix add / mult: matrix1 + matrix2; matrix1 * matrix2
    # Dot product: matrix1 @ matrix2

    # Ensures that the returned torque is in the range [-2, 2]
    return max(-2, min(2, torque))

# --------------------------------------------------
# STEP 1: GYMNASIUM PENDULUM DATA GENERATOR
# --------------------------------------------------
def generate_pendulum_data(true_mass = 1.5, length = 1.0, g = 10.0, dt = 0.05, steps = 100):
    r"""
    Generates synthetic Gymnasium Pendulum trajectories.
    Dynamics: \ddot{\theta} = (3g / (2l)) * sin(\theta) + (3 / (m * l^2)) * u
    """
    np.random.seed(42)
    theta = 0.5
    thdot = 0.0
    trajectory = []

    for _ in range(steps):
        u = float(np.random.uniform(-2.0, 2.0))
        thdotdot = (3 * g / (2 * length)) * np.sin(theta) + (3 / (true_mass * length ** 2)) * u
        thdot_next = thdot + thdotdot * dt
        theta_next = theta + thdot_next * dt

        trajectory.append({
            "cos_th": float(np.cos(theta)),
            "sin_th": float(np.sin(theta)),
            "thdot": float(thdot),
            "thdot_next": float(thdot_next),
            "u": u,
            "dt": dt
        })
        theta, thdot = theta_next, thdot_next

    return trajectory, true_mass

def run_pendulum_simulation(true_mass = 1.5, length = 1.0, g = 10.0, dt = 0.05, steps = 100, controller = None):
    np.random.seed(42)
    #theta = 0.5
    theta = 0.26
    thdot = 0.0
    trajectory = []
    total_cost = 0

    theta_weight = 20
    thdot_weight = 2
    torque_weight = 0.1

    theta_list = []
    thdot_list = []
    u_list = []

    for _ in range(steps):
        # Uses our controller for u, rather than random[-2, 2]
        u = controller(theta, thdot)
        thdotdot = (3 * g / (2 * length)) * np.sin(theta) + (3 / (true_mass * length ** 2)) * u
        thdot_next = thdot + thdotdot * dt
        theta_next = theta + thdot_next * dt

        trajectory.append({
            "cos_th": float(np.cos(theta)),
            "sin_th": float(np.sin(theta)),
            "thdot": float(thdot),
            "thdot_next": float(thdot_next),
            "u": u,
            "dt": dt
        })

        if theta < math.pi:
            neg_pos_theta = theta
        else: # theta >= math.pi
            #neg_pos_theta = 2*math.pi - theta
            neg_pos_theta = -2*math.pi + theta
        neg_pos_theta = (theta + np.pi) % (2 * np.pi) - np.pi

        #cost = theta_weight * theta**2
        cost = theta_weight * neg_pos_theta**2
        cost += thdot_weight * thdot**2
        cost += torque_weight * u**2

        total_cost += cost
        print(f"theta at step {_}: {theta}")
        if _ == steps-1:
            print(f"Final theta: {neg_pos_theta}")
            print(f"Final thdot: {thdot}")
            print(f"Final u: {u}")
        print(f"theta at step {_}: {neg_pos_theta}")
        #print(f"thdot at step {_}: {thdot}")
        #print(f"u at step {_}: {u}")

        #theta_list.append(theta)
        theta_list.append(neg_pos_theta)
        thdot_list.append(thdot)
        u_list.append(u)

        theta, thdot = theta_next, thdot_next

    plt.figure(figsize = (10, 6))
    plt.scatter(range(1, steps+1), theta_list, color = '#002B5C', alpha = 0.8,
                edgecolors = 'black',
                s = 60, label = 'Agent Theta values')
    plt.title('Theta values at each step in the simulation', fontsize = 14,
              fontweight = 'bold', pad = 15)
    plt.xlabel('Step Number', fontsize = 12)
    plt.ylabel('Theta (radians)', fontsize = 12)
    plt.xticks(range(0, steps + 1, 5))
    plt.grid(True, linestyle = ':', alpha = 0.6)
    plt.legend(fontsize = 11, loc = 'upper right')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize = (10, 6))
    plt.scatter(range(1, steps + 1), thdot_list, color = '#002B5C', alpha = 0.8,
                edgecolors = 'black',
                s = 60, label = 'Agent Thdot values')
    plt.title('Thdot values at each step in the simulation', fontsize = 14,
              fontweight = 'bold', pad = 15)
    plt.xlabel('Step Number', fontsize = 12)
    plt.ylabel('Thdot (radians / second)', fontsize = 12)
    plt.xticks(range(0, steps + 1, 5))
    plt.grid(True, linestyle = ':', alpha = 0.6)
    plt.legend(fontsize = 11, loc = 'upper right')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize = (10, 6))
    plt.scatter(range(1, steps + 1), u_list, color = '#002B5C', alpha = 0.8,
                edgecolors = 'black',
                s = 60, label = 'Agent u values')
    plt.title('u values at each step in the simulation', fontsize = 14,
              fontweight = 'bold', pad = 15)
    plt.xlabel('Step Number', fontsize = 12)
    plt.ylabel('u (Newton * meter)', fontsize = 12)
    plt.xticks(range(0, steps + 1, 5))
    plt.grid(True, linestyle = ':', alpha = 0.6)
    plt.legend(fontsize = 11, loc = 'upper right')
    plt.tight_layout()
    plt.show()

    return total_cost


# --------------------------------------------------
# STEP 2: TOOL EXECUTION ENGINE (Act & Observe)
# --------------------------------------------------
def execute_python_tool(code_str: str, trajectory_data: list) -> dict:
    """ Executes agent-generated code inside a controlled scope. """
    local_scope = {"trajectory": trajectory_data, "np": np, "curve_fit": curve_fit}
    try:
        exec(code_str, local_scope)
        if "estimate_mass" in local_scope:
            est_m = local_scope["estimate_mass"](trajectory_data)
            return {"status": "success", "estimated_mass": float(est_m), "error": None}
        else:
            return {"status": "error", "estimated_mass": None,
                    "error": "Function 'estimate_mass(trajectory)' not found."}
    except Exception as e:
        return {"status": "error", "estimated_mass": None, "error": str(e)}

def execute_controller_tool(code_str: str, est_m: int) -> dict:
    local_scope = {"est_m": est_m, "np": np, "curve_fit": curve_fit}
    try:
        exec(code_str, local_scope)
        if "controller" in local_scope:
            controller = local_scope["controller"]
            total_cost = run_pendulum_simulation(controller=controller)
            #torque = local_scope["controller"](theta, thdot)
            #return {"status": "success", "torque_applied": float(torque), "error": None}
            return {"status": "success", "total_cost": float(total_cost), "error": None}
        else:
            #return {"status": "error", "torque_applied": None,
            #        "error": "Function 'controller(theta, thdot)' not found."}
            return {"status": "error", "total_cost": None,
                    "error": "Function 'controller(theta, thdot)' not found."}
    except Exception as e:
        #return {"status": "error", "torque_applied": None, "error": str(e)}
        return {"status": "error", "total_cost": None, "error": str(e)}


# --------------------------------------------------
# STEP 3: AGENTIC CLASS (Perceive-Reason-Act-Observe Loop)
# --------------------------------------------------
class PendulumEstimationAgent:
    def __init__(self, agent_id: int):
        self.agent_id = agent_id
        self.memory = []

    def perceive_and_reason(self, trajectory_sample: list) -> str:
        system_prompt = r"""You are an expert in system identification, classical mechanics, numerical methods, and scientific Python programming.

Your task is to return only valid Python code (inside a single python block) defining exactly one function:

def estimate_mass(trajectory):
    ...

Do not include explanations or any text outside the code block.

The input trajectory is a list of dictionaries. Each element contains:

cos_th
sin_th
thdot
thdot_next
u
dt

The pendulum obeys the dynamics

θ
¨
=
2l
3g
	​

sin(θ)+
ml
2
3
	​

u

where

g=10.0
l=1.0

The unknown parameter is only the mass m.

Use all trajectory samples to estimate the mass as accurately as possible.

Recommended approach:

Compute angular acceleration from finite differences:
thdotdot = (thdot_next - thdot) / dt
Rearrange the dynamics into a linear model:
thdotdot - (3*g/(2*l))*sin(theta)
      = (3/(m*l*l))*u

Let

y = thdotdot - (3*g/(2*l))*sin_th

Estimate the slope

k = 3/(m*l*l)

using a least-squares fit through the origin:

k = np.dot(u, y) / np.dot(u, u)

(use all samples simultaneously).

Compute
m = 3.0 / k
Improve numerical robustness:
ignore samples with extremely small |u| (e.g. <1e-8)
guard against divide-by-zero
ensure the returned mass is positive
if the estimate is invalid, fall back to a median of per-sample estimates
if still invalid, return 1.0

Requirements:

Use only numpy.
Do not use randomness.
Do not hardcode the answer.
Return a single positive float.
Produce concise, deterministic, robust code.
"""

        user_prompt = f"""[PERCEPTION - Trajectory Sample]:
{json.dumps(trajectory_sample[:3], indent = 2)}

[EPISODIC MEMORY - Previous Attempts]:
{json.dumps(self.memory, indent = 2)}

Generate the Python estimation code now."""

        response = client.chat.completions.create(
            model = MODEL_NAME,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature = 0.2
        )
        #if response is None:
        #    print("content: None")
        #else:
        #    print(f"content: {response.choices[0].message.content}")
        return response.choices[0].message.content

    def create_controller(self, est_m: int) -> str:
        system_prompt = fr"""You are an expert in nonlinear control, optimal control, linear systems, and scientific Python programming.
Your task is to return ONLY valid executable Python code defining exactly one function:
def controller(theta, thdot):
 ...
Do not include markdown, code fences, explanations, comments outside the code, or any surrounding text.
The generated code will be executed using exec() in a fresh Python namespace.
Requirements:
Define exactly one function named controller(theta, thdot).
Return exactly one numeric torque value.
Every import, variable, constant, matrix, and helper function used by controller() must be defined inside controller().
Do not reference any undefined variables.
Do not rely on global variables.
Use only numpy and scipy.linalg.solve_continuous_are.
If importing packages, perform the imports inside controller().
Pendulum dynamics:
θ̈ = (3g/(2L)) sin(θ) + (3/(mL²)) u
where
g = 10.0
 L = 1.0
 m = {est_m}
Use ONLY the provided estimated mass {est_m}. Do not assume or hardcode any other mass.
The controller will be evaluated by simulating:
Initial state:
 theta = 0.5
 thdot = 0.0
Simulation:
 dt = 0.05
 100 time steps
Cost:
J = Σ (20*theta**2 + 2*thdot**2 + 0.1*u**2)
The objective is to minimize J.
Design a continuous-time LQR controller about the equilibrium theta = 0.
Use the following exact linearization:
A = np.array([
 [0.0, 1.0],
 [15.0, 0.0]
 ])
B = np.array([
 [0.0],
 [3.0 / m]
 ])
Use exactly
Q = np.diag([20.0, 2.0])
R = np.array([[0.1]])
Compute the Riccati solution using exactly
P = solve_continuous_are(A, B, Q, R)
Do NOT unpack the return value.
Compute the gain using exactly
K = np.linalg.inv(R) @ B.T @ P
Represent the state using exactly
x = np.array([
 [theta],
 [thdot]
 ])
Compute the control using exactly
u = float((-(K @ x)).item())
Saturate before returning:
u = max(-2.0, min(2.0, u))
return u
Array shape requirements:
A: (2,2)
 B: (2,1)
 Q: (2,2)
 R: (1,1)
 P: (2,2)
 K: (1,2)
 x: (2,1)
Do not reshape arrays.
 Do not squeeze arrays.
 Do not flatten arrays.
 Do not transpose x.
 Do not implement a custom Riccati solver.
 Do not use discrete-time LQR.
 Do not use control.lqr.
 Do not use scipy.signal.
 Do not unpack solve_continuous_are.
 The output must consist solely of executable Python code defining controller(theta, thdot).

"""

        user_prompt = f"""[EPISODIC MEMORY - Previous Attempts]:
{json.dumps(self.memory, indent = 2)}

Generate the Python controller code now."""

        response = client.chat.completions.create(
            model = MODEL_NAME,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature = 0.2
        )
        #if response is None:
        #    print("No controller text returned")
        #else:
        #    print(f"Returned controller: {response.choices[0].message.content}")
        return response.choices[0].message.content

    def run_trial(self, trajectory_data: list, max_retries: int = 3):
        for step in range(max_retries):
            # 1 & 2. Perceive & Reason
            response_text = self.perceive_and_reason(trajectory_data)

            # Extract Python block
            match = re.search(r"```python(.*?)```", response_text, re.DOTALL)
            code = match.group(1).strip() if match else response_text.strip()

            # 3 & 4. Act & Observe
            result = execute_python_tool(code, trajectory_data)

            # 5. Loop Back / Adaptation
            if result["status"] == "success" and result["estimated_mass"] > 0:
                self.memory.append(
                    {"step": step, "status": "SUCCESS", "m": result["estimated_mass"]})
                return result["estimated_mass"]
            else:
                self.memory.append({"step": step, "status": "FAILED", "error": result["error"]})

        return None

    def run_simulation(self, est_m: int, max_retries: int = 3):
        for step in range(max_retries):
            response_text = self.create_controller(est_m)

            match = re.search(r"```python(.*?)```", response_text, re.DOTALL)
            code = match.group(1).strip() if match else response_text.strip()

            result = execute_controller_tool(code, est_m)
            #print(f"Result: {result}")

            #if result["status"] == "succeeded" and result["torque_applied"] is not None:
            if result["status"] == "success" and result["total_cost"] is not None:
                #self.memory.append( {"step": step, "status": "SUCCESS", "u": result["torque_applied"]} )
                self.memory.append({"step": step, "status": "SUCCESS", "total_cost": result["total_cost"]})
                #return result["torque_applied"]
                return result["total_cost"]
            else:
                self.memory.append( {"step": step, "status": "FAILED", "error": result["error"]} )

        return None


# --------------------------------------------------
# BONUS: Function that returns q1 and q3 of a list (used for outlier detection)
# --------------------------------------------------

def quartile(masses):
    sorted_masses = sorted(masses)
    q1, q3 = np.quantile(sorted_masses, [0.25, 0.75])
    return q1, q3
# Ex. 0 1 2 3 4 5 6 7 8 9
# len = 10; len // 2 = 5; len // 4 = 2

# Ex. 0 1 2 3 4 5 6 7 8
# len = 9; len // 2 = 4; len // 4 = 2

# Ex. 0 1 2 3 4 5 6 7
# len = 8; len // 2 = 4; len // 4 = 2

# Ex. 0 1 2 3 4 5 6
# len = 7; len // 2 = 3; len // 4 = 1


# --------------------------------------------------
# STEP 4: RUN 50 INDEPENDENT EXPERIMENTS & PLOT SCATTER
# --------------------------------------------------
if __name__ == "__main__":
    from scipy.linalg import solve_continuous_are
    m = 1.0

    A = np.array([
        [0.0, 1.0],
        [15.0, 0.0]
    ])

    B = np.array([
        [0.0],
        [3.0 / m]
    ])

    Q = np.diag([20.0, 2.0])
    R = np.array([[0.1]])

    P = solve_continuous_are(A, B, Q, R)

    K = np.linalg.inv(R) @ B.T @ P
    #print(K)

    #print("=== KCS-Lab Agentic Pendulum Estimation (50 Independent Runs) ===")
    #trajectory, true_mass = generate_pendulum_data(true_mass = 1.5)
    trajectory, true_mass = generate_pendulum_data(true_mass = 1.0)
    print(f"Ground Truth Mass: {true_mass} kg\n")

    run_indices = []
    estimated_masses = []
    total_costs = []

    NUM_TRIALS = 5

    # Loop over 50 independent agentic calls
    for run_idx in range(1, 1 + NUM_TRIALS):
        agent = PendulumEstimationAgent(agent_id = run_idx)
        m_est = agent.run_trial(trajectory)
        total_cost = agent.run_simulation(m_est)
        # ADJUST TO ACTUALLY RETURN THE TOTAL COST
        # ADJUST TO RUN 100 STEPS (rather than just one)

        run_indices.append(run_idx)
        estimated_masses.append(m_est)
        total_costs.append(total_cost)
        print(
            f"Run {run_idx:02d}/{NUM_TRIALS} | Estimated Mass: {m_est} | Status: {'SUCCESS' if m_est else 'FAILED'}"
        )
        print(
            f"Run {run_idx:02d}/{NUM_TRIALS} | Total Cost: {total_cost} | Status: {'SUCCESS' if total_cost is not None else 'FAILED'}"
        )

    # Summary Statistics
    #valid_runs = [idx for idx, m, J in zip(run_indices, estimated_masses, total_costs) if m is not None and J is not None]
    valid_mass_runs = [idx for idx, m in zip(run_indices, estimated_masses) if m is not None]
    valid_cost_runs = [idx for idx, J in zip(run_indices, total_costs) if J is not None]
    valid_masses = [m for m in estimated_masses if m is not None]
    valid_costs = [J for J in total_costs if J is not None]
    log_valid_costs = [math.log2(J) for J in total_costs if J is not None]

    q1, q3 = quartile(valid_masses)
    IQR = q3 - q1
    min_value = q1 - (1.5 * IQR)
    max_value = q3 + (1.5 * IQR)

    print(min_value, max_value, valid_masses)

    non_outlier_masses = [m for m in valid_masses if min_value <= m <= max_value]
    outlier_masses = [m for m in valid_masses if m < min_value or m > max_value]
    num_outliers = len(outlier_masses)

    if valid_masses:
        print("\n================ FINAL STATISTICAL RESULTS ================")
        print(f"Successful Runs:     {len(valid_masses)} / {NUM_TRIALS}")
        print(f"True Mass:           {true_mass:.3f} kg")
        print(f"Mean Estimated Mass: {np.mean(valid_masses):.3f} kg")
        print(f"Standard Deviation:  {np.std(valid_masses):.3f} kg")
        print(f"Mean Absolute Error: {np.mean(np.abs(np.array(valid_masses) - true_mass)):.3f} kg")
        print(f"Non-outlier: Mean Estimated Mass: {np.mean(non_outlier_masses):.3f} kg")
        print(f"Non-outlier: Standard Deviation: {np.std(non_outlier_masses):.3f} kg")
        print(f"Non-outlier: Mean Absolute Error: {np.mean(np.abs(np.array(non_outlier_masses) - true_mass)): .3f} kg")
        print(f"Num outliers: {num_outliers}")
        print(f"Outliers: {outlier_masses}")

        # --------------------------------------------------
        # GENERATE AND SAVE SCATTER PLOT
        # --------------------------------------------------
        plt.figure(figsize = (10, 6))

        # Plot estimated mass scatter points
        plt.scatter(valid_mass_runs, valid_masses, color = '#002B5C', alpha = 0.8, edgecolors = 'black',
                    s = 60, label = 'Agent Estimated Mass')

        # Horizontal line for Ground Truth
        plt.axhline(y = true_mass, color = '#FFC72C', linestyle = '--', linewidth = 2.5,
                    label = f'Ground Truth ({true_mass} kg)')

        # Plot styling according to KCS-Lab design
        plt.title('KCS-Lab Agentic AI Mass Estimation Across 50 Independent Runs', fontsize = 14,
                  fontweight = 'bold', pad = 15)
        plt.xlabel('Run Index (Independent Agent Calls)', fontsize = 12)
        plt.ylabel('Estimated Mass (kg)', fontsize = 12)
        plt.xticks(range(0, NUM_TRIALS + 1, 5))
        plt.grid(True, linestyle = ':', alpha = 0.6)
        plt.legend(fontsize = 11, loc = 'upper right')
        plt.tight_layout()

        # Save scatter plot to file
        plot_filename = 'estimated_mass_scatter.png'
        plt.savefig(plot_filename, dpi = 300)
        print(f"\n[INFO] Scatter plot successfully generated and saved to '{plot_filename}'.")
        plt.show()

    if valid_costs:
        print("\n================ FINAL STATISTICAL RESULTS ================")
        print(f"Successful Runs:     {len(valid_costs)} / {NUM_TRIALS}")
        print(f"Mean Cost: {np.mean(valid_costs):.3f}")

        # --------------------------------------------------
        # GENERATE AND SAVE SCATTER PLOT
        # --------------------------------------------------
        plt.figure(figsize = (10, 6))

        # Plot estimated mass scatter points
        #plt.scatter(valid_cost_runs, valid_costs, color = '#002B5C', alpha = 0.8, edgecolors = 'black',
        #            s = 60, label = 'Agent Total Costs')

        # Trying a log scale to see if that can showcase differences between relatively smaller costs
        plt.scatter(valid_cost_runs, log_valid_costs, color = '#002B5C', alpha = 0.8, edgecolors = 'black',
                    s = 60, label = 'Agent Total Costs')

        # Horizontal line for Ground Truth
        # WE DONT NEED A LINE SINCE THERE IS NO (TRUE WEIGHT)
        #plt.axhline(y = true_mass, color = '#FFC72C', linestyle = '--', linewidth = 2.5,
        #            label = f'Ground Truth ({true_mass} kg)')

        # Plot styling according to KCS-Lab design
        plt.title('KCS-Lab Agentic AI Total Costs Across 50 Independent Runs', fontsize = 14,
                  fontweight = 'bold', pad = 15)
        plt.xlabel('Run Index (Independent Agent Calls)', fontsize = 12)
        plt.ylabel('Total Cost (J)', fontsize = 12)
        plt.xticks(range(0, NUM_TRIALS + 1, 5))
        plt.grid(True, linestyle = ':', alpha = 0.6)
        plt.legend(fontsize = 11, loc = 'upper right')
        plt.tight_layout()

        # Save scatter plot to file
        plot_filename = 'total_cost_scatter.png'
        plt.savefig(plot_filename, dpi = 300)
        print(f"\n[INFO] Scatter plot successfully generated and saved to '{plot_filename}'.")
        plt.show()

    else:
        print("no valid costs")
