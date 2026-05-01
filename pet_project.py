import numpy as np

def activation_function(x):
    return 1 / (1 + np.exp(-x))   # Сигмоида

def derivative_activation_function(x):
    f = activation_function(x) 
    return f * (1 - f)

def mse_loss(y_true, y_predict):
    return ((y_true - y_predict) ** 2).mean()

class my_neural_network:
    def __init__(self):
        #Веса:
        self.w_1 = np.random.normal()
        self.w_2 = np.random.normal()
        self.w_3 = np.random.normal()
        self.w_4 = np.random.normal()
        self.w_5 = np.random.normal()
        self.w_6 = np.random.normal()
        #Сдвиги:
        self.b_1 = np.random.normal()
        self.b_2 = np.random.normal()
        self.b_3 = np.random.normal()
    def feedforward(self, x):
        h_1 = activation_function(self.w_1 * x[0] + self.w_2 * x[1] + self.b_1)  #Первый нейрон скрытого слоя
        h_2 = activation_function(self.w_3 * x[0] + self.w_4 * x[1] + self.b_2)  #Второй нейрон скрытого слоя
        output = activation_function(self.w_5 * h_1  + self.w_6 * h_2 + self.b_3) #Выходной слой
        return output
    
    def training(self, dataframe, Y_trues):
        alpha = 0.1 #Скорость обучения
        N = 1000 
        for n in range(N):
            for x, y_true in zip(dataframe, Y_trues):
                Sum_1 = self.w_1 * x[0] + self.w_2 * x[1] + self.b_1
                h_1 = activation_function(Sum_1)

                Sum_2 = self.w_3 * x[0] + self.w_4 * x[1] + self.b_2
                h_2 = activation_function(Sum_2)

                Sum_3 = self.w_5 * h_1  + self.w_6 * h_2 + self.b_3
                output = activation_function(Sum_3)
                y_predict = output

                #Вычисление частных производных функции потерь L(w_1, ... ,w_6, b_1, ... , b_3): обозначение наследуем из УРЧП
                L_y_predict = -2 * (y_true - y_predict)
                y_predict_w_5= h_1 * derivative_activation_function(Sum_3)
                y_predict_w_6 = h_2 * derivative_activation_function(Sum_3)
                y_predict_b_3 = derivative_activation_function(Sum_3)
                y_predict_h_1 = self.w_5 * derivative_activation_function(Sum_3)
                y_predict_h_2 = self.w_6 * derivative_activation_function(Sum_3)
                h_1_w_1 = x[0] * derivative_activation_function(Sum_1)
                h_1_w_2 = x[1] * derivative_activation_function(Sum_1)
                h_1_b_1 = derivative_activation_function(Sum_1)
                h_2_w_3 = x[0] * derivative_activation_function(Sum_2)
                h_2_w_4 = x[1] * derivative_activation_function(Sum_2)
                h_2_b_2 = derivative_activation_function(Sum_2)

                #Обучение весов и сдвигов методом градиентного спуска:
                self.w_1 -= alpha * L_y_predict *y_predict_h_1 * h_1_w_1
                self.w_2 -= alpha * L_y_predict *y_predict_h_1 * h_1_w_2
                self.b_1 -= alpha * L_y_predict *y_predict_h_1 * h_1_b_1
                self.w_3 -= alpha * L_y_predict *y_predict_h_2 * h_2_w_3
                self.w_4 -= alpha * L_y_predict *y_predict_h_2 * h_2_w_4
                self.b_2 -= alpha * L_y_predict *y_predict_h_2 * h_2_b_2
                self.w_5 -= alpha * L_y_predict *y_predict_w_5
                self.w_6 -= alpha * L_y_predict *y_predict_w_6
                self.b_3 -= alpha * L_y_predict *y_predict_b_3

            if n % 10 == 0:
                y_predict = np.apply_along_axis(self.feedforward, 1, dataframe)
                Loss = mse_loss(Y_trues, y_predict)
                print(f"Эпоха {n}, {Loss:.3f}")
                
dataframe =np.array(
    [
        [-2, -1],
        [25, 6],
        [17, 4],
        [-15, -6]
    ]
)


Y_trues =np.array(
    [
        1,
        0,
        0,
        1
    ]
)

neural_network = my_neural_network()
neural_network.training(dataframe, Y_trues)
#Тестовые  данные:
Alice = np.array([-7, -3]) #128 фунтов,63 дюйма(52.35 кг. и 160 см.)
Artur = np.array([20, 2]) #155 фунтов, 68 дюймов(63.4 кг. и 173 см.)


Artur_predict = neural_network.feedforward(Artur)
Alice_predict = neural_network.feedforward(Alice)
print(f"Artur: {Artur_predict:.3f}")
print(f"Alice: {Alice_predict:.3f}")












                 











