import json
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from openai import OpenAI
import random
import math


client = OpenAI(
    base_url = "http://localhost:11434/v1",
    api_key = "ollama"  # Dummy API key for local server
)
MODEL_NAME = "qwen2.5-coder:7b"  # Local model choice

ALL_NUM_SAMPLES = 1000
initial_list = []
for i in range(ALL_NUM_SAMPLES):
    theta_0 = random.uniform(-math.pi, math.pi)
    thdot_0 = random.uniform(-1, 1)
    initial_list.append([theta_0, thdot_0])

def cost(k, A, B, R, Q, num_horizon, num_samples):
    total_cost = 0
    # k = np.array([k])
    k = np.array(k)

    for i in range(num_samples):
        #theta_0 = random.uniform(-math.pi, math.pi)
        #thdot_0 = random.uniform(-1, 1)

        theta_0 = initial_list[i][0]
        thdot_0 = initial_list[i][1]

        x_0 = np.array([
            [theta_0],
            [thdot_0]
        ])

        x = x_0
        curr_cost = 0

        for t in range(num_horizon):
            # print(x.T)
            # print(Q)
            # print(k)
            # print(x)
            u_t = -(k @ x)
            # print(u_t)
            # print(u_t.T)
            curr_cost += u_t.T @ R @ u_t
            curr_cost += x.T @ Q @ x

            # print(curr_cost)

            x = next_x(A, B, x, u_t)

        total_cost += curr_cost[0][0]

    return total_cost / num_samples


def next_x(A, B, x, u):
    # return x + (A @ x + B @ u)
    return A @ x + B @ u


def string_to_list_ast(string):
    import ast

    try:
        # str.split('char', max_splits)
        spliced = string.split('[', 1)[1]
    except Exception as e:
        print(f"Invalid string_to_list: {string}\nError: {e}")
        return None

    result = ast.literal_eval(spliced)
    return result


def string_to_list_me(string):
    result = []

    in_list = False
    in_pair = False
    first_element = False
    second_element = False
    curr_str = ""
    curr_list = [0.0, 0.0]
    for char in string:
        # print(char)
        if not in_list:
            if char == '[':
                in_list = True
            continue

        if not second_element and char == ']':
            in_list = False
            break

        if not in_pair:
            if char == '[':
                in_pair = True
            continue

        # elif char == ']':
        #    in_pair = False
        #    continue

        if not first_element:
            if char == ' ':
                curr_str = ""
                # print("second_element time")
                second_element = True
                continue
            curr_str = char
            first_element = True
            continue
        elif not second_element:
            if char == ',':
                # print(curr_str)
                curr_list[0] = float(curr_str)
                curr_str = ""
                first_element = False
                continue
            curr_str += char
            continue

        if second_element:
            # print("yes second_element")
            # print(char)
            # print(char == ']')
            if char == ']':
                # print("it's joever for ]")
                curr_list[1] = float(curr_str)
                # print(curr_list)
                result.append(curr_list.copy())
                curr_str = ""
                second_element = False
                in_pair = False
                continue
            curr_str += char

    return result


if __name__ == "__main__":
    # optimal_k = [[12.3], [3.25]]

    all_values_and_costs = []

    thdot_string = "thdot_t+1 = thdot_t + ((3 * g / (2 * l)) * sin(theta_t) + (3 / (m * (l**2))) * u) * dt"
    theta_string = "theta_t+1 = theta_t + thdot_t+1 * dt"
    m = 1.0
    l = 1.0
    g = 10.0
    dt = 0.05

    system_prompt = rf"""
You are an expert in system identification, classical mechanics, and numerical methods.

You are going to analyze the dynamics of a pendulum system, then determine the matrices A and B that govern the changes in the system.\

The pendulum dynamics for the angular velocity is {thdot_string}.\
The pendulum dynamics for the angle is {theta_string}.\
m = {m}. l = {l}. g = {g}. dt = {dt}.\

The goal is to identify the A and B for the discrete-time linear model:
x_(t+1) = A x_t + B u_t
where:
x_t = [theta_t, thdot_t]^T\

The returned matrices must have:
A.shape == (2,2)
B.shape == (2,1)\

Return ONLY the A and B matrices with their numerical values (e.g. [[A_11, A_12], [A_21, A_22]] \n [[B_11], [B_21]])
"""

    user_prompt = f"""
Generate the A and B matrices now. Do NOT provide any other text or code OTHER than the A and B matrices.w
"""

    # I was using an LLM to generate the A and B values, but idk if it's working
    # So I just used an external LLM (ChatGPT AND Gemini) to get the values
    """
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
    """

    A = np.array([
        [1.0375, 0.05],
        [0.75, 1.0]
    ])
    B = np.array([
        [0.0075],
        [0.15]
    ])

    Q = np.array([
        [10.0, 0.0],
        [0.0, 1.0]
    ])
    R = np.array([
        [0.1]
    ])

    # optimal_k = [[12.3], [3.25]]
    optimal_k = [[12.3, 3.25]]
    # for i in range(10):
    #    optimal_cost = cost(optimal_k, A, B, R, Q, 50, 1000)
    #    print(f"Optimal cost: {optimal_cost}")
    optimal_cost = cost(optimal_k, A, B, R, Q, 50, ALL_NUM_SAMPLES)
    print(f"Optimal k: {optimal_k[0]}")
    print(f"Optimal cost: {optimal_cost}")

    provided_k_list = [
        [[34.0, 8.5]],
        [[36.0, 9.0]],
        [[32.0, 8.0]],
        [[38.0, 9.5]],
        [[30.0, 7.5]],
        [[40.0, 10.0]],
        [[35.0, 7.8]],
        [[33.0, 9.2]],
        [[37.0, 8.3]],
        [[31.0, 8.8]]
    ]

    # I think k is a 1x2 array, which is what we have
    for i in range(10):
        # corresponding_cost = cost(np.array([provided_k_list[i]]), A, B, R, Q, 100, 100)
        corresponding_cost = cost(provided_k_list[i], A, B, R, Q, 50, ALL_NUM_SAMPLES)
        provided_k_list[i].append(corresponding_cost)
        # Format is now [ [k_theta, k_thdot], cost ]
        # Can access value using list[i]
        # Calling value[0] yields the [k_theta, k_thdot] pair
        # Calling value[1] yields the cost

    for value_and_cost in provided_k_list:
        all_values_and_costs.append(value_and_cost)

    curr_best = []
    for thing in sorted(all_values_and_costs, key = lambda x: x[1]):
        curr_best.append(thing)
    print(f"Original best: {curr_best[0]}")
    for line in curr_best:
        what = []
        what.append(line[0])
        what.append(round(float(line[1]), 3))
        print(what)

    NUM_PROMPTS = 10

    for prompt_num in range(1, NUM_PROMPTS + 1):
        if prompt_num == 1:
            print("Original prompt")
        else:
            print(f"Reprompt: {prompt_num}'th prompt overall")

        # Uses curr_best instead of all_values_and_costs
        system_prompt = rf"""
        You are an expert in system identification, classical mechanics, and numerical methods.

        Your goal is to look at sample inputs, as well as their corresponding costs, and produce 5 new inputs meant to minimize their cost.

        Each entry in the provided list is in the format:\
        [theta_controller, thdot_controller], corresponding_cost\

        The provided list is: {curr_best}

        Propose 5 unique theta_controller, thdot_controller pairs that are DIFFERENT from all the pairs in the provided list AND yield a lower cost than all the pairs in the list.\
        You do NOT need access to the cost function, as you are simply making educated guesses based on the provided values.\

        Return ONLY the proposed pairs in the following format:\
        [\
            [theta_controller_1, thdot_controller_1],\
            [theta_controller_2, thdot_controller_2],\
            [theta_controller_3, thdot_controller_3],\
            [theta_controller_4, thdot_controller_4],\
            [theta_controller_5, thdot_controller_5]
        ]
        """

        user_prompt = f"""
        Generate the pairs now. Do NOT provide any text OTHER than the list of pairs.
        """

        # I was using an LLM to generate the A and B values, but idk if it's working
        # So I just used an external LLM (ChatGPT AND Gemini) to get the values

        response = client.chat.completions.create(
            model = MODEL_NAME,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature = 0.2
        )
        #if response is None:
        #   print("content: None")
        #else:
        #   print(f"content: {response.choices[0].message.content}")

        new_list = string_to_list_me(response.choices[0].message.content)
        # print(new_list)

        # new_values_and_costs = [[]] * len(new_list)
        new_values_and_costs = [[] for i in range(len(new_list))]
        # print(new_values_and_costs)
        for i in range(len(new_values_and_costs)):
            # print(new_list[i])
            # print(new_values_and_costs[i])
            new_values_and_costs[i].append(new_list[i])

        # print(new_values_and_costs)

        for i in range(len(new_values_and_costs)):
            # corresponding_cost = cost(np.array([provided_k_list[i]]), A, B, R, Q, 100, 100)
            corresponding_cost = cost(new_values_and_costs[i], A, B, R, Q, 50, ALL_NUM_SAMPLES)
            new_values_and_costs[i].append(corresponding_cost)

        # print(new_values_and_costs)
        for thing in new_values_and_costs:
            # print(thing[0])
            # print(thing[1])
            all_values_and_costs.append(thing)

        # print(all_values_and_costs)
        # print(len(all_values_and_costs))

        # print(sorted(all_values_and_costs, key = lambda x: x[1]))
        curr_best = []
        for i in range(10):
            curr_best.append(sorted(all_values_and_costs, key = lambda x: x[1])[i])
        print(curr_best)
        print("Current best option:")
        print(curr_best[0])

    print("Final best options:")
    print(curr_best)
    print("Best option:")
    print(curr_best[0])
    for line in curr_best:
        what = []
        what.append(line[0])
        what.append(round(float(line[1]), 3))
        print(what)