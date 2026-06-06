import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

n = 6
start = (0,0)
goal = (5,5)

barriers = [
    (1,1),(1,2),
    (2,2),(3,3),
    (4,1),(4,2)
]
Q = np.zeros((n,n,4))

alpha = 0.1
gamma = 0.9
epsilon = 0.2
episodes = 1200
def step(s,a):
   x,y = s

    if a==0 and x>0:
        x -=1

    elif a==1 and y>0:
        y -=1

    elif a==2 and x<n-1:
        x +=1

    elif a==3 and y<n-1:
        y +=1

    ns=(x,y)

    if ns in barriers:
        return s,-50
    if ns==goal:
        return ns,100

    return ns,-1


# TRAINING

for _ in range(episodes):

    s=start

    while s!=goal:

        x,y=s

        if random.random()<epsilon:
            a=random.randint(0,3)
        else:
            a=np.argmax(Q[x,y])

        ns,r=step(s,a)

        nx,ny=ns

        Q[x,y,a]=Q[x,y,a] + alpha*(
            r + gamma*np.max(Q[nx,ny])
            - Q[x,y,a]
        )

        s=ns


# PATH EXTRACTION

s=start
path=[start]

while s!=goal:

    x,y=s

    a=np.argmax(Q[x,y])

    s,_=step(s,a)

    if s in path:
        break

    path.append(s)



# VISUALIZATION

grid=np.zeros((n,n))

for b in barriers:
    grid[b]=1

for p in path:
    grid[p]=2

grid[start]=3
grid[goal]=4


cmap=ListedColormap(
    ['white','black','yellow','green','red']
)

plt.figure(figsize=(8,8))

plt.imshow(grid,cmap=cmap)
plt.grid(True)

plt.title(
    "Q-Learning with Barriers",
    fontsize=15
)

for i in range(n):
    for j in range(n):

        if (i,j)==start:
            plt.text(j,i,'S',
                     ha='center',
                     va='center')

        elif (i,j)==goal:
            plt.text(j,i,'G',
                     ha='center',
                     va='center')

        elif (i,j) in barriers:
            plt.text(j,i,'X',
                     ha='center',
                     va='center')

        elif (i,j) in path:
            plt.text(j,i,'*',
                     ha='center',
                     va='center')


legend=[
Patch(fc='green',label='Start'),
Patch(fc='red',label='Goal'),
Patch(fc='black',label='Barrier'),
Patch(fc='yellow',label='Path')
]

plt.legend(
    handles=legend,
    loc='upper right'
)

plt.show()