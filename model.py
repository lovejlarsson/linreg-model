from numpy import *

def run():
    # Laddar data från textfil eller egen matris
    points = genfromtxt('data.txt', delimiter=',')

    # Hyperparametrar
    learning_rate = 0.01
    num_iterationer = 1000

    #Räta linjens ekvation y = kx + m
    k_start = 0.0
    m_start = 0.0

