## Sistema de Prediccion de Tipo de Carroceria
Diseñado e implementado con una red neuronal de aprendizaje automatico supervisado mediante TensorFlow. Cada 2 a 6 segundos  aproximadamente genera una prediciion de cualquier segmento indefinidamente

Instalacion

Crea un entorno virtual con Python 3.11 (requerido por TensorFlow):

   python3.11 -m venv venv

Activa el entorno virtual:

Windows: venv\Scripts\activate
Mac/Linux: source venv/bin/activate

Instala las dependencias:

   pip install -r requirements.txt

Ejecuta el proyecto:

   py main.py

El sistema predice el tipo de carroceria de un automovil (sedan, crossover, hatch, van, vagon, other) a partir de 4 caracteristicas numericas capturadas por sensores:

Precio del vehiculo en USD$15,000 

Kilometraje Distancia recorrida (miles)80

Cilindrada Volumen del motor en litros 2.0 L

Año Año de fabricacion del vehiculo 2015