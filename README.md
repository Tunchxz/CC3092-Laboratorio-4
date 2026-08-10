# Laboratorio 4: Mecanismo de Atención desde cero

Implementación desde cero, **usando únicamente PyTorch** (sin `nn.MultiheadAttention`, sin `nn.LSTM`, `nn.Embedding`, `nn.Linear`, sin `loss.backward()`), del mecanismo de **atención de producto punto escalado** sobre el Seq2Seq Encoder-Decoder con celdas LSTM del Laboratorio 3. El decoder ya no recibe un vector de contexto fijo `c = h_T^enc`, sino un contexto **dinámico** `c̃_s` recalculado en cada paso como combinación ponderada de todos los hidden states del encoder.

Se implementan tanto el **forward pass** como el **backward pass** (backpropagation manual), incluyendo las dos rutas del gradiente que salen de `c̃_s` (hacia los values y hacia los scores vía softmax):

```
oración_EN → [E_enc] → [Encoder LSTM] → H_enc  (T, d_hid)
                                          |
                        K = H_enc W_K^T  |  V = H_enc W_V^T
                                          |
<SOS>+oración_ES → [E_dec] → [Decoder LSTM] → h_s^dec → q_s = W_Q h_s^dec
                                          |
                        α = softmax(K q_s / √d_k) → c̃_s = V^T α
                                          |
                        [h_s^dec ; c̃_s] → [W_out+softmax] → predicción
```

## Cómo ejecutar el notebook

Requiere Python 3.

1. (Recomendado) Crear un entorno virtual e instalar dependencias:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Abrir el notebook y ejecutar las celdas **en orden**:

   ```bash
   jupyter notebook Laboratorio-4.ipynb
   ```

   O ejecutarlo completo sin interfaz gráfica:

   ```bash
   jupyter nbconvert --to notebook --execute --inplace Laboratorio-4.ipynb
   ```
