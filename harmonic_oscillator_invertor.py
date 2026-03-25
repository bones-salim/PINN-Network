import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt



#DATA (noisy data)
def exact_solution(d,w0,t):
    w=np.sqrt(w0**2-d**2)
    phi=np.arctan(-d/w)
    A=1/np.cos(phi)
    cos=np.cos(w*t+phi)
    exp=np.exp(-d*t)
    u=A*cos*exp
    return u

d,w0=2,20
t_obs=torch.rand(40).view(-1,1)
u_obs=exact_solution(d,w0,t_obs)+0.04*torch.randn_like(t_obs)


t_test=torch.linspace(0,1,300).view(-1,1)

#MODEL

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
    
torch.manual_seed(123)
pinn=FCN(1,1,32,3)

t_physics=torch.linspace(0,1,30).view(-1,1).requires_grad_(True)

k=w0**2
mu=nn.Parameter(torch.zeros(1,requires_grad=True))
optimizer=torch.optim.Adam(list(pinn.parameters())+[mu],lr=0.001)
mu_list=[]
lambda1=1e4

for i in range(25001):
    optimizer.zero_grad()


    u_physics=pinn(t_physics)
    dudt_physics=torch.autograd.grad(u_physics,t_physics,torch.ones_like(u_physics),create_graph=True)[0]
    d2udt2=torch.autograd.grad(dudt_physics,t_physics,torch.ones_like(dudt_physics),create_graph=True)[0]
    physics_loss=torch.mean((d2udt2+mu*dudt_physics+k*u_physics)**2)


    u_pred=pinn(t_obs)
    data_loss=torch.mean((u_pred-u_obs)**2)
    loss=physics_loss+lambda1*data_loss
    loss.backward()
    optimizer.step()
    mu_list.append(mu.item())
    print(f"Epoch {i}, physics_Loss: {physics_loss.item()}, data_Loss: {lambda1*data_loss.item()}, d mu: {mu.item()}")
    if i % 5000 == 0:
        u = pinn(t_test).detach()
        plt.figure(figsize=(6,2.5))
        plt.scatter(t_obs[:,0], u_obs[:,0], label="Noisy observations", alpha=0.6)
        plt.plot(t_test[:,0], u[:,0], label="PINN solution", color="tab:green")
        plt.title(f"Training step {i}, mu inversion ")
        plt.legend()
        plt.show()
plt.plot(mu_list)
plt.xlabel('Epoch')
plt.ylabel('mu')
plt.title('mu convergence')
plt.show()
