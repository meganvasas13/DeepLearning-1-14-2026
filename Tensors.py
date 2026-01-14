import torch
from matrepr import mprint
import numpy as np

X = torch.tensor([
    [5,7,9], 
    [4,3,1]
])


print(X)
print('Dimension', X.dim())
print(X.shape)


#Row vector
X = torch.tensor([
    [5,7,9], 
])


#Column Vector
X = torch.tensor([
    [5],
    [7],
    [9] 
])
