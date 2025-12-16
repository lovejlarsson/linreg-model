from numpy import *
import pandas as pd

#Beräkna felet (avståndet) för alla punkter från linjen
def errorCalc(points, k, m):
    totalError = 0
    for i in range(0, len(points)):
        x = points[i, 0]
        y = points[i, 1]
        #faktiska y-värde subtraherat med y-värde på linjen
        totalError += (y - (k * x + m)) ** 2
    #retuernerar medelvärdet
    return totalError / float(len(points))

def gradientDescentRunner(points, k_start, m_start, learning_rate, num_iterationer):
    m = m_start
    k = k_start

    #Rör oss ner för gradienten
    for i in range(num_iterationer):
        m, k = stepGradient(array(points), m, k, learning_rate)
    return [m, k]

def stepGradient(points, m_current, k_current, learning_rate):
    m_gradient = 0
    k_gradient = 0

    for i in range(0, len(points)):
        x = points[i, 0]
        y = points[i, 1]
        N = float(len(points))
        #Beräkna derivatan
        m_gradient += -(2/N) * (y - (k_current * x + m_current))
        k_gradient += -(2/N) * x * (y - (k_current * x + m_current))
    #!Notera learning raten
    new_m = m_current - (learning_rate * m_gradient)
    new_k = k_current - (learning_rate * k_gradient)
    return [new_m, new_k]

def run():
    # Laddar data från .csv filen, väljer rätt kolonner och tar bort dåliga rader
    points = pd.read_csv("dataset.csv", header=0, usecols=(5,6)).apply(pd.to_numeric, errors="coerce")
    points = points[(points != 0).all(axis=1)]
    points = points.dropna()
    # Om värden är för stora eller om k-värdet blir för högt kan värdena ej beräknas
    print(points.describe())
    points = points.to_numpy()

    # Hyperparametrar
    learning_rate = 0.000000000001
    num_iterationer = 1000

    #Räta linjens ekvation y = kx + m
    k_start = 0.0
    m_start = 0.0

    print("Startvärden: k = {}, m = {}. Error = {}".format(k_start, m_start, errorCalc(points, k_start, m_start)))
    [m, k] = gradientDescentRunner(points, k_start, m_start, learning_rate, num_iterationer)
    print("Slutvärden: k = {}, m = {}. Error = {}".format(k_start, m_start, errorCalc(points, k, m)))

if __name__ == '__main__':
    run()