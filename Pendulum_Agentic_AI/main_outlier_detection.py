import json
import re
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


# --------------------------------------------------
# STEP 3: AGENTIC CLASS (Perceive-Reason-Act-Observe Loop)
# --------------------------------------------------
class PendulumEstimationAgent:
    def __init__(self, agent_id: int):
        self.agent_id = agent_id
        self.memory = []

    def perceive_and_reason(self, trajectory_sample: list) -> str:
        system_prompt = r"""Topic: Estimating the physical mass parameter of a pendulum system from discrete trajectory data.Intent: Generate an executable Python function estimate_mass(trajectory) that processes trajectory logs to solve for the mass $m$ using physics-informed optimization or algebraic inversion.Purpose: Provide an exact, high-accuracy estimate of the ground-truth mass $m$ by fitting the system's differential equations of motion to the synthetic simulation state entries.You are an expert physics and software engineering AI. Your task is to write a single, self-contained Python function estimate_mass(trajectory) that accurately calculates the mass ($m$) of a pendulum system from a given trajectory dataset.Technical Context & Dynamics:Each element in the trajectory list is a dictionary containing the following keys representing the state at step $k$:cos_th: $\cos(\theta)$sin_th: $\sin(\theta)$thdot: $\dot{\theta}$ (angular velocity)thdot_next: $\dot{\theta}_{\text{next}}$ (angular velocity at the next step)u: $u$ (applied torque)dt: time step size $\Delta t$The system follows the continuous-time angular acceleration equation:$$\ddot{\theta} = \frac{3g}{2l} \sin(\theta) + \frac{3}{m l^2} u$$Assume the constants $g = 10.0$ $\text{m/s}^2$ and length $l = 1.0$ $\text{m}$.Requirements:Define a top-level function estimate_mass(trajectory) that takes trajectory as an argument and returns a single float representing the estimated mass ($m$).Calculate angular acceleration $\ddot{\theta}$ using finite differences:$$\ddot{\theta} \approx \frac{\text{thdot\_next} - \text{thdot}}{\text{dt}}$$Rearrange the dynamics equation to solve for mass $m$, or perform linear regression / curve fitting using scipy.optimize.curve_fit or numpy.linalg.lstsq on the torque $u$ and acceleration terms:$$u \cdot \left(\frac{3}{m l^2}\right) \approx \ddot{\theta} - \frac{3g}{2l} \sin(\theta)$$Handle edge cases (such as division by zero when torque $u \approx 0$) by filtering out small control values or using least squares over all samples.Return ONLY executable Python code inside a single python  block. Do not include markdown narrative, preamble, or explanation outside the block."""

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
        if response is None:
            print("content: None")
        else:
            print(f"content: {response.choices[0].message.content}")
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
    print("=== KCS-Lab Agentic Pendulum Estimation (50 Independent Runs) ===")
    trajectory, true_mass = generate_pendulum_data(true_mass = 1.5)
    print(f"Ground Truth Mass: {true_mass} kg\n")

    run_indices = []
    estimated_masses = []

    NUM_TRIALS = 20

    # Loop over 50 independent agentic calls
    for run_idx in range(1, 1 + NUM_TRIALS):
        agent = PendulumEstimationAgent(agent_id = run_idx)
        m_est = agent.run_trial(trajectory)

        run_indices.append(run_idx)
        estimated_masses.append(m_est)
        print(
            f"Run {run_idx:02d}/50 | Estimated Mass: {m_est} | Status: {'SUCCESS' if m_est else 'FAILED'}")

    # Summary Statistics
    valid_runs = [idx for idx, m in zip(run_indices, estimated_masses) if m is not None]
    valid_masses = [m for m in estimated_masses if m is not None]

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
        print(f"Successful Runs:     {len(valid_masses)} / 50")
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
        plt.scatter(valid_runs, valid_masses, color = '#002B5C', alpha = 0.8, edgecolors = 'black',
                    s = 60, label = 'Agent Estimated Mass')

        # Horizontal line for Ground Truth
        plt.axhline(y = true_mass, color = '#FFC72C', linestyle = '--', linewidth = 2.5,
                    label = f'Ground Truth ({true_mass} kg)')

        # Plot styling according to KCS-Lab design
        plt.title('KCS-Lab Agentic AI Mass Estimation Across 50 Independent Runs', fontsize = 14,
                  fontweight = 'bold', pad = 15)
        plt.xlabel('Run Index (Independent Agent Calls)', fontsize = 12)
        plt.ylabel('Estimated Mass (kg)', fontsize = 12)
        plt.xticks(range(0, 51, 5))
        plt.grid(True, linestyle = ':', alpha = 0.6)
        plt.legend(fontsize = 11, loc = 'upper right')
        plt.tight_layout()

        # Save scatter plot to file
        plot_filename = 'estimated_mass_scatter.png'
        plt.savefig(plot_filename, dpi = 300)
        print(f"\n[INFO] Scatter plot successfully generated and saved to '{plot_filename}'.")
        plt.show()
