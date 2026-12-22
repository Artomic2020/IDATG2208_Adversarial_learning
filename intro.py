import tensorflow as tf
t = tf.constant([[1., 2., 3.], [4., 5., 6.]]) # matrix
print(t) 

print(t.shape)
print(t.dtype)

print(t[:, 1:]) #keep every row and take columns from index 1 onward.

print(t[..., 1, tf.newaxis]) #takes the second column and gives it shape (2, 1)

print(t+10)

print(tf.square(t))

print (t @ tf.transpose(t)) #prints the dot product of each row of t with every row of t. The @ operator performs matrix multiplication.


import numpy as np

a = np.array([2.,4.,5.])
print(tf.constant(a))

print(t.numpy()) # or np.array(t)

print(tf.square(a)) # => [4., 16., 25.]

#tf uses 32-bit precision, less RAM  alternatively can set np. to dtype=tf.float32, integer and float consistency



