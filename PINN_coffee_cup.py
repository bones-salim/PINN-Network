import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
from torch.autograd import grad

#Global variables
T_ENV=25.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    print("Using CPU !!! check setup")



def grad(outputs, inputs):
    """Computes the partial derivative of 
    an output with respect to an input."""
    return torch.autograd.grad(
        outputs, 
        inputs, 
        grad_outputs=torch.ones_like(outputs), 
        create_graph=True
    )


class PINN(nn.Module):
    def __init__(self,num_layers=10,num_neurons=100,act=nn.ReLU()):
        super().__init__()
        layers=[]
        layers.append(nn.Linear(1,num_neurons))
        for _ in range(num_layers-1):
            layers.extend([nn.Linear(num_neurons,num_neurons),act])
        layers.append(nn.Linear(num_neurons,1))
        self.network=nn.Sequential(*layers)
        self.r=nn.Parameter(data=torch.tensor([0.]))
    def forward(self,x):
        return self.network(x.reshape(-1,1)).squeeze()

def physics_loss_discovery(model: torch.nn.Module):
    ts = torch.linspace(0, 10, steps=50,).view(-1,1).requires_grad_(True).to(DEVICE)
    temps = model(ts)
    dT = grad(temps, ts)[0]
    # use the differentiable parameter instead
    pde = model.r * (T_ENV - temps) - dT
    
    return torch.mean(pde**2)


#### Training loop

#synthetic data generation 
# Example ground truth (you can replace this)
true_r = 0.01

t_data = torch.linspace(0, 10, 200).view(-1, 1)
T_data = (T_ENV + (80 - T_ENV) * torch.exp(-true_r * 100*t_data))/40  # cooling law

t_data = t_data.to(DEVICE)
T_data = T_data.to(DEVICE)

#Loading Model and optimizer
model=PINN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
num_epochs=2000
loss_list=[]


for epoch in range(num_epochs):
    optimizer.zero_grad()
    #loss=physics_loss_discovery(model)
    y_pred=model(t_data)
    mse_loss=nn.MSELoss()(y_pred, T_data)
    total_loss=mse_loss
    total_loss.backward()
    optimizer.step()
    loss_list.append(total_loss.item())
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, MSE Loss: {mse_loss.item():.6f}, Learned r: {model.r.item():.6f}")

t_test = torch.linspace(0, 2, 100).view(-1, 1)
with torch.no_grad():
    T_pred = 40*model(t_test.to(DEVICE)).cpu().numpy()
T_gt=T_ENV + (80 - T_ENV) * torch.exp(-true_r * t_test).numpy()

plt.figure(figsize=(10, 6))
plt.plot(t_test.numpy(), T_gt, label='Ground Truth', linestyle='dashed')
plt.plot(t_test.numpy(), T_pred, label='PINN Prediction')
plt.legend()
plt.xlabel('Time (s)')
plt.ylabel('Temperature (°C)')
plt.title('PINN Prediction vs Ground Truth for Coffee Cooling')
plt.show()