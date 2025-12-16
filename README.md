# linreg-model
A machine learning model for computing linear regressions in Python

### How to use
1. Clone the repo
2. Use the existing dataset or import your own
3. (Note that model requires a .csv file, but this could easily be changed 'pd.read_csv')
4. (Select what columns you want to use)
5. Run the model from terminal in repo directory with ```python3 model.py```
6. If any errors occur, have a look at the dataset or learning rate

### How it works
The model starts with a basic values for k and m, in y = kx + m. For these values the model calculates the Mean Squared Error (MSE) for all points.
This results in a surface where k and m are parameters, and z the value (error) looking like this image. ![Surface of loss](https://github.com/user-attachments/assets/95c31ac9-49d4-4dcb-8e33-5b082f4f0238)

The gradient is the vector that for a given point, has the direction towards the steepest increase of error from that point. If we invert the gradient we get the gradient descent, which instead leads us to the lowest point which in our case means smallest error! The variables learning rate and number of iterations are two important variables in this calculation.

- The learning rate decides how much we want to go in the direction of the gradient descent. Having a too big learning rate could result in overshooting the minimum and diverging, which means exploding values e.g (inf - inf = NaN)
- The number of iterations decides for how many iterations we will do the calculations and moving of gradient descent.
