import random
import time
import threading
import Prediccion as predict
import Entrenador as trainer
 
MODEL_PATH = "modelo_car.keras"
META_PATH = "modelo_car_meta.npz"
 

def hilo_prediccion():
    print("\nPrediccion de tipo de carroceria desde sensores")
    print("=" * 50)

    while True:
        precio, kilometraje, cilindrada, anio = medicion_sensores()
        resultado = predict.predecir([precio, kilometraje, cilindrada, anio])

        print("\nMediciones de sensores:")
        print(f"  Precio:      ${precio:,.0f} USD")
        print(f"  Kilometraje: {kilometraje:.0f} miles")
        print(f"  Cilindrada:  {cilindrada:.1f} L")
        print(f"  Año:         {anio}")

        print("\nResultado de prediccion:")
        print(f"  Tipo de carroceria: {resultado['etiqueta'].upper()}")
        print(f"  Confianza:          {resultado['confianza']:.2%}")

        print("\n  Probabilidades por categoria:")
        for categoria, prob in sorted(resultado["probabilidades"].items(), key=lambda x: -x[1]):
            barra = "█" * int(prob * 20)
            print(f"    {categoria:<12} {prob:.2%}  {barra}")

        print("-" * 50)
        time.sleep(2)


RANGOS_SENSORES = {
    "precio":      (1000,   80000),   # USD
    "kilometraje": (0,      400),     # miles (miles recorridas)
    "cilindrada":  (0.8,    6.0),     # litros
    "anio":        (2000,   2016),    # año de fabricacion
}
 
 
def medicion_sensores():
    """Simula la lectura de 4 sensores del carro con valores realistas."""
    precio      = random.uniform(*RANGOS_SENSORES["precio"])
    kilometraje = random.uniform(*RANGOS_SENSORES["kilometraje"])
    cilindrada  = round(random.uniform(*RANGOS_SENSORES["cilindrada"]), 1)
    anio        = random.randint(*RANGOS_SENSORES["anio"])
 
    return precio, kilometraje, cilindrada, anio
 
 
def interfaz_prediccion_desde_sensores():
    print("\nPrediccion de tipo de carroceria desde sensores")
    print("=" * 50)
 
    while True:
        precio, kilometraje, cilindrada, anio = medicion_sensores()
        resultado = predict.predecir([precio, kilometraje, cilindrada, anio])
 
        print("\nMediciones de sensores:")
        print(f"  Precio:      ${precio:,.0f} USD")
        print(f"  Kilometraje: {kilometraje:.0f} miles")
        print(f"  Cilindrada:  {cilindrada:.1f} L")
        print(f"  Año:         {anio}")
 
        print("\nResultado de prediccion:")
        print(f"  Tipo de carroceria: {resultado['etiqueta'].upper()}")
        print(f"  Confianza:          {resultado['confianza']:.2%}")
 
        print("\n  Probabilidades por categoria:")
        for categoria, prob in sorted(resultado["probabilidades"].items(), key=lambda x: -x[1]):
            barra = "█" * int(prob * 20)
            print(f"    {categoria:<12} {prob:.2%}  {barra}")
 
        print("-" * 50)
        time.sleep(2)
 
 
def main():
    cargado = predict.cargar_modelo_y_meta(model_path=MODEL_PATH, meta_path=META_PATH)

    if cargado is None:
        print("No existe modelo entrenado. Entrenando nuevo modelo...")
        trainer.entrenar_y_guardar(model_path=MODEL_PATH, meta_path=META_PATH)
    else:
        print("Modelo y metadatos cargados exitosamente.")

    t = threading.Thread(target=hilo_prediccion, daemon=True)
    t.start()
    t.join()
 
 
 
if __name__ == "__main__":
    main()