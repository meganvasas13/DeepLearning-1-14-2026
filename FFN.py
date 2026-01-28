import torch
import numpy as np
'''
X = torch.tensor([
    [2.0]
])
Y = torch.tensor([
    [5.0]
])
w = torch.tensor([
    [3.0]
])
b = torch.tensor([
    [1.0]
])

yhat = X@w + b 
r = yhat - Y 
SSE = r.T@r #Sum of Squared Errors
loss = SSE/1 
print(loss)

#Another Example with multi dimensional data

X = torch.tensor([
    [4.0],
    [6.0] 
])
w = torch.tensor(3)
b = torch.tensor(10)
Y = torch.tensor([
    [5],
    [16]
])
yHat = X*w + b
r = yHat - Y 
SSE = r.T@r 
loss = SSE/2
print(loss)
'''
X = torch.tensor([
    [2.0,3.0]
])
Y = torch.tensor([
    [30.0]
])
w = torch.tensor([
    [4.0],
    [5.0]
])
b = torch.tensor([
    [1.0]
])
yHat = X*w + b
r = yHat - Y 
SSE = r.T@r 
loss = SSE/1
print(loss)


#if x is a 5X3 then w must be 3X1, yHat must be 5X1, and Y must be 5X1