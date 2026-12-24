#pragma once
#include "cuatroEnRaya.h"
#include <iostream>
#include <string>
#include <vector>

/**
 * @brief Representa una capa densa (totalmente conectada) de la red neuronal.
 * @tparam T Tipo numérico de los pesos y sesgos (normalmente double).
 */
template <typename T> struct Capa {
  std::vector<std::vector<T>> pesos; ///< Matriz de pesos [neuronas_salida][neuronas_entrada].
  std::vector<T> bias;               ///< Vector de sesgos [neuronas_salida].
};

/**
 * @brief Red neuronal multicapa (MLP 84 -> 128 -> 64 -> 7) para jugar a 4 en raya.
 */
class iaRaya {
private:
  /**
   * @brief Almacena las activaciones de todas las capas en una pasada forward
   *        para reutilizarlas durante la retropropagación sin recalcularlas.
   */
  struct Activaciones {
    std::vector<double> h1; ///< Salida de c1 tras aplicar ReLU (128).
    std::vector<double> h2; ///< Salida de c2 tras aplicar ReLU (64).
    std::vector<double> y;  ///< Salida de c3 tras aplicar Softmax (7 probabilidades).
  };

  Capa<double> c1; ///< Primera capa oculta: 84 entradas -> 128 neuronas (ReLU).
  Capa<double> c2; ///< Segunda capa oculta: 128 entradas -> 64 neuronas (ReLU).
  Capa<double> c3; ///< Capa de salida: 64 entradas -> 7 columnas (Softmax).

  /// Inicializa los pesos de una capa usando distribución normal (estilo He).
  void inicializador(Capa<double> &);
  /// Escribe pesos y sesgos de una capa en formato binario.
  static void escribirCapa(std::ostream &, const Capa<double> &);
  /// Lee pesos y sesgos de una capa desde un flujo binario.
  static void leerCapa(std::istream &, Capa<double> &);
  /// Convierte el tablero (6x7) en un vector de 84 entradas (2 canales: propias y rival).
  static std::vector<double> aplanar(int tablero[][C]);
  /// Ejecuta el paso hacia adelante devolviendo las activaciones de las 3 capas.
  Activaciones forward(const std::vector<double> &) const;

public:
  /// Crea la red con pesos inicializados aleatoriamente y sesgos a 0.01.
  iaRaya();
  /// Carga una red previamente guardada desde un archivo binario.
  iaRaya(const std::string &ruth);
  ~iaRaya();

  /// Elige la columna válida con mayor puntuación en el vector de salida.
  int movimiento(const std::vector<double> &, int tablero[][C]) const;
  /// Calcula las probabilidades de salida (Softmax) para una entrada de 84 valores.
  std::vector<double> Salida(const std::vector<double> &) const;

  /// Entrena la red mediante partidas de self-play durante `epoch` episodios.
  void Entrenar(int epoch);
  /// Entrena la red enfrentándola contra otro modelo (pendiente de implementar).
  void Entrenar(int epoch, const iaRaya &);

  /// Guarda los pesos y sesgos actuales del modelo en un archivo binario.
  void guardar(const std::string &) const;

  friend std::ostream &operator<<(std::ostream &o, const iaRaya &);
};
