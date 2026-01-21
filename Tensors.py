import torch
from matrepr import mprint
import numpy as np
'''
#a tensor that only contains a number has 0 dimensions
X = torch.tensor(3)

X = torch.tensor([
    [5,7,9], 
    [4,3,1]
])


print(X)
mprint(X) #prints the matrix in anice format
print('Dimension', X.dim())
print(X.shape)
mprint(X.T) #transpose or flips the rows and columns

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
'''

#2 dimensional tensors are like matrices
#We want to add two matrices
A = torch.tensor([
    [1,3],
    [5,2]
])
B = torch.tensor([
    [2,7],
    [10,1]
])  
mprint(A+B)

#we also need to multiply tensors > we do this using hadamard multiplication (which we just multiply each element to the corresponding element)
mprint(A*B)

#we also need scalar multiplication where we multply each element in a tensor by a integer/float or scalar
mprint(A*4)



#Matrix Multiplication
A = torch.tensor([
    [2,7],
    [3,4]
])
B = torch.tensor([
    [1,2],
    [5,3]
])  
print(A@B)
