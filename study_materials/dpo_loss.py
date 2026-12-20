import torch
import torch.nn.functional as F


# Log probabilities assigned by the original model.
reference_chosen = torch.tensor(-5.0)
reference_rejected = torch.tensor(-6.0)

# Log probabilities assigned by the model being trained.
policy_chosen = torch.tensor(-3.0, requires_grad=True)
policy_rejected = torch.tensor(-8.0, requires_grad=True)

beta = 0.1

# Calculate how much each response's log probability
# has changed relative to the reference model.
chosen_change = policy_chosen - reference_chosen
rejected_change = policy_rejected - reference_rejected

# A larger positive margin means the policy increasingly
# favors the chosen response relative to the reference.
margin = chosen_change - rejected_change

# Calculate the standard DPO sigmoid loss.
loss = -F.logsigmoid(beta * margin)

# Calculate gradients.
loss.backward()

print("Chosen change:", chosen_change.item())
print("Rejected change:", rejected_change.item())
print("Preference margin:", margin.item())
print("DPO loss:", loss.item())

print("Chosen gradient:", policy_chosen.grad.item())
print("Rejected gradient:", policy_rejected.grad.item())