import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

def exact_solution(d,w0,t):
    w=np.sqrt(w0**2-d**2)
    phi=np.arctan(-d/w)
    A=1/np.cos(phi)
    cos=np.cos(w*t+phi)
    exp=np.exp(-d*t)
    u=A*cos*exp
    return u

class FCN(nn.Module):
    def __init__(self, N_INPUT, N_OUTPUT, N_HIDDEN,N_LAYERS):
        super().__init__()
        activation=nn.Tanh()

        self.fcs=nn.Sequential(*[nn.Linear(N_INPUT,N_HIDDEN),activation])

        self.fch=nn.Sequential(
            *(nn.Sequential(*[nn.Linear(N_HIDDEN,N_HIDDEN),activation]) for _ in range(N_LAYERS-1)))

        self.fce=nn.Linear(N_HIDDEN,N_OUTPUT)
    def forward(self,x):
        x=self.fcs(x)
        x=self.fch(x)
        x=self.fce(x)
        return x
#torch.manual_seed(132)
pinn=FCN(1,1,32,3)

t_boundary=torch.tensor(0.).view(-1,1).requires_grad_(True)
t_physics=torch.linspace(0,1,30).view(-1,1).requires_grad_(True)

d,w0=2,20
mu,k=2*d,w0**2
t_test=torch.linspace(0,1,300).view(-1,1)
u_exact=exact_solution(d,w0,t_test)
optimizer=torch.optim.Adam(pinn.parameters(),lr=0.001)
lambda1=0.1
lambda2=0.0001
loss_list=[]
for i in range(15001):
    optimizer.zero_grad()

    #Boundary_loss
    u_boundary=pinn(t_boundary)

    loss_1=(torch.squeeze(u_boundary)-1)**2

    dudt=torch.autograd.grad(u_boundary,t_boundary,torch.ones_like(u_boundary),create_graph=True)[0]

    loss_2=(torch.squeeze(dudt)-0)**2

    #Physics loss
    u_physics=pinn(t_physics)

    dudt_physics=torch.autograd.grad(u_physics,t_physics,torch.ones_like(u_physics),create_graph=True)[0]
    d2udt2=torch.autograd.grad(dudt_physics,t_physics,torch.ones_like(dudt_physics),create_graph=True)[0]

    physics_loss=torch.mean((d2udt2+mu*dudt_physics+k*u_physics)**2)

    #total loss
    loss= loss_1 + lambda1*loss_2 + lambda2*physics_loss
    loss.backward()
    optimizer.step()
    loss_list.append(loss.item())
    if i % 5000 == 0:
        u = pinn(t_test).detach()
        plt.figure(figsize=(6,2.5))
        plt.scatter(t_physics.detach()[:,0],
                    torch.zeros_like(t_physics)[:,0], s=20, lw=0, color="tab:green", alpha=0.6)
        plt.scatter(t_boundary.detach()[:,0],
                    torch.zeros_like(t_boundary)[:,0], s=20, lw=0, color="tab:red", alpha=0.6)
        plt.plot(t_test[:,0], u_exact[:,0], label="Exact solution", color="tab:grey", alpha=0.6)
        plt.plot(t_test[:,0], u[:,0], label="PINN solution", color="tab:green")
        plt.title(f"Training step {i}")
        plt.legend()
        plt.show()
    #print(u.abs().mean().item(), dudt.abs().mean().item(), d2udt2.abs().mean().item())
        pass
plt.figure(figsize=(10,6))
plt.plot(loss_list   , label='Total Loss')
plt.show()