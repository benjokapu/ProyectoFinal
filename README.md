# MalarIA

Red neuronal convolucional (CNN) en TensorFlow/Keras que detecta malaria a partir de imágenes de células sanguíneas.

Proyecto de un equipo de 5 personas. **Mi rol:** diseño y entrenamiento del modelo, evaluación de métricas e interpretabilidad con Grad-CAM.

## Resultados

Evaluación sobre 5.536 imágenes de test, que el modelo no vio durante el entrenamiento:

| Métrica | Valor |
| --- | --- |
| Accuracy | 98,5 % |
| Precision | 97,7 % |
| Recall | 99,3 % |
| ROC AUC | 0,985 |

Matriz de confusión: 2.717 sanas bien clasificadas, 64 falsos positivos, 19 falsos negativos y 2.736 infectadas bien clasificadas.

## Datos

- Dataset de Kaggle con 27.574 imágenes de células sanguíneas: 13.790 infectadas y 13.784 sanas.
- Imágenes redimensionadas a 100×100 píxeles.
- División 60 % entrenamiento, 20 % validación y 20 % test (semilla 456).

## Modelo

CNN propia de 641.194 parámetros:

1. Reescalado de píxeles (1/255)
2. Conv2D (8 filtros, 3×3) + ReLU + MaxPooling, dos veces
3. Flatten
4. Dense (128) + ReLU
5. Dense (2) + Softmax

Entrenamiento: optimizador Adam, 10 épocas, batch de 32. Diagrama en `model_architecture.png`.

## Interpretabilidad (Grad-CAM)

Los notebooks `grad_cam.ipynb` y `GradCam_Keras_Example.ipynb` aplican Grad-CAM para ver qué zonas de cada imagen influyen en la predicción del modelo.

## Estructura del repositorio

- `MalarIA.ipynb`: carga de datos, entrenamiento y evaluación del modelo.
- `evaluation.ipynb`: carga del modelo entrenado y resumen de su arquitectura.
- `grad_cam.ipynb`, `GradCam_Keras_Example.ipynb`: Grad-CAM.
- `trained_model_2.keras`: modelo entrenado.
- `imagenes_de_prueba/`: imágenes de ejemplo.
- `imagenes_todas/`: dataset completo (`Parasitized` y `Uninfected`).

## Cómo ejecutarlo

```bash
git clone https://github.com/benjokapu/ProyectoFinal
cd ProyectoFinal
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt tensorflow seaborn
jupyter notebook
```

Abrí `MalarIA.ipynb` para ver el entrenamiento y la evaluación completa.

## Tecnologías

Python, TensorFlow/Keras, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Jupyter.
