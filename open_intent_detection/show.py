import numpy as npy
import torch

Q = torch.tensor(npy.load("Q.npy"))
Dpos = torch.tensor(npy.load("Dpos.npy"))
Dneg = torch.tensor(npy.load("Dneg.npy"))
C = torch.tensor(npy.load("C.npy"))


with open("Q.txt", mode="w") as f:
    for i in Q:
        print(i, file=f)
with open("Dpos.txt", mode="w") as f:
    for i in Dpos:
        print(sorted(i.tolist()), file=f)
with open("Dneg.txt", mode="w") as f:
    for i in Dneg:
        print(i.tolist(), file=f)
with open("C.txt", mode="w") as f:
    for i in C:
        print(i, file=f)

    '''
    D = torch.bmm(rotate_matrix, torch.transpose(rotate_matrix, 1, 2))
    for i, d in enumerate(D):
        t = torch.sqrt(torch.diag(d))
        Q = torch.mm(torch.diag(t).inverse(), rotate_matrix[i])
        print(sorted(t.tolist()), file=f)
        #print(Q, file=f)
    '''