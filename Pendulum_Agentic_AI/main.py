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
            print("estimate_mass IS in local scope")
            est_m = local_scope["estimate_mass"](trajectory_data)
            print(f"est_m: {est_m}")
            return {"status": "success", "estimated_mass": float(est_m), "error": None}
        else:
            print("estimate_mass is NOT in local scope")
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
        system_prompt = r"""You are an expert Python and system-identification assistant. Your task is to write a single, self-contained Python function named estimate_mass(trajectory) that estimates the pendulum mass from the provided trajectory data as accurately as possible.

Requirements:

Return only valid Python code in a fenced python code block.

Define exactly one function: estimate_mass(trajectory).

The function must accept a list of trajectory dictionaries. Each item contains: cos_th, sin_th, thdot, thdot_next, u, and dt.

Use the known pendulum update model:

𝜔
˙
𝑡
=
3
𝑔
2
𝑙
sin
⁡
(
𝜃
𝑡
)
+
3
𝑚
𝑙
2
𝑢
𝑡
ω
˙
  
t
​
 = 
2l
3g
​
 sin(θ 
t
​
 )+ 
ml 
2
 
3
​
 u 
t
​
 
with 
𝑔
=
10.0
g=10.0 and 
𝑙
=
1.0
l=1.0.

Reconstruct 
𝜃
𝑡
θ 
t
​
  from sin_th and cos_th using np.arctan2(sin_th, cos_th).

Estimate acceleration using thdot_next - thdot divided by dt.

Fit the unknown mass 
𝑚
m using least squares over all trajectory samples.

Handle angle wrapping correctly.

Be robust to small numerical noise.

Do not use any external libraries beyond numpy and, if needed, scipy.optimize.curve_fit.

The function must return a single positive floating-point mass estimate.

Prefer a closed-form or linear least-squares solution if possible.

Ensure the code is efficient, concise, and directly executable.

If there are multiple reasonable approaches, choose the one that best exploits the dynamics equation above and uses all samples for estimation.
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
# STEP 4: RUN 50 INDEPENDENT EXPERIMENTS & PLOT SCATTER
# --------------------------------------------------
if __name__ == "__main__":
    print("=== KCS-Lab Agentic Pendulum Estimation (50 Independent Runs) ===")
    trajectory, true_mass = generate_pendulum_data(true_mass = 1.5)
    print(f"Ground Truth Mass: {true_mass} kg\n")

    run_indices = []
    estimated_masses = []

    NUM_TRIALS = 5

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

    if valid_masses:
        print("\n================ FINAL STATISTICAL RESULTS ================")
        print(f"Successful Runs:     {len(valid_masses)} / 50")
        print(f"True Mass:           {true_mass:.3f} kg")
        print(f"Mean Estimated Mass: {np.mean(valid_masses):.3f} kg")
        print(f"Standard Deviation:  {np.std(valid_masses):.3f} kg")
        print(f"Mean Absolute Error: {np.mean(np.abs(np.array(valid_masses) - true_mass)):.3f} kg")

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
