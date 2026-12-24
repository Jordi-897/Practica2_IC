#include "iaRaya.hpp"
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
// Tamaño exacto en bytes de un modelo serializado (pesos + bias de c1, c2 y c3)
// para validar la integridad del archivo al cargarlo.
constexpr std::streamoff BYTES_MODELO = static_cast<std::streamoff>(
    (128 * 84 + 128 + 64 * 128 + 64 + 7 * 64 + 7) * sizeof(double));
}

// Constructor por defecto: reserva las dimensiones de las 3 capas, inicializa
// los sesgos a 0.01 (evita neuronas ReLU muertas al inicio) y los pesos aleatoriamente.
iaRaya::iaRaya()
    : c1({std::vector<std::vector<double>>(128, std::vector<double>(84)),
          std::vector<double>(128, 0.01)}),
      c2({std::vector<std::vector<double>>(64, std::vector<double>(128)),
          std::vector<double>(64, 0.01)}),
      c3({std::vector<std::vector<double>>(7, std::vector<double>(64)),
          std::vector<double>(7, 0.01)}) {
  inicializador(c1);
  inicializador(c2);
  inicializador(c3);
}

iaRaya::~iaRaya() = default;

// Inicialización aleatoria con distribución normal N(0, sqrt(2 / n_salidas)).
void iaRaya::inicializador(Capa<double> &capa) {
  std::random_device rd;
  std::mt19937 gen(rd());

  double stddev = std::sqrt(2.0 / static_cast<double>(capa.pesos.size()));

  std::normal_distribution<double> dist(0.0, stddev);

  for (std::size_t i = 0; i < capa.pesos.size(); i++) {
    for (std::size_t j = 0; j < capa.pesos[0].size(); j++) {
      capa.pesos[i][j] = dist(gen);
    }
  }
}

// Serializa una capa completa (primero todas las filas de pesos, luego el bias).
void iaRaya::escribirCapa(std::ostream &os, const Capa<double> &capa) {
  for (const auto &fila : capa.pesos) {
    os.write(reinterpret_cast<const char *>(fila.data()),
             static_cast<std::streamsize>(fila.size() * sizeof(double)));
  }

  os.write(reinterpret_cast<const char *>(capa.bias.data()),
           static_cast<std::streamsize>(capa.bias.size() * sizeof(double)));

  if (!os) {
    throw std::runtime_error("Error escribiendo el modelo");
  }
}

// Deserializa una capa desde flujo binario en el mismo orden en que se escribió.
void iaRaya::leerCapa(std::istream &is, Capa<double> &capa) {
  for (auto &fila : capa.pesos) {
    is.read(reinterpret_cast<char *>(fila.data()),
            static_cast<std::streamsize>(fila.size() * sizeof(double)));
  }

  is.read(reinterpret_cast<char *>(capa.bias.data()),
          static_cast<std::streamsize>(capa.bias.size() * sizeof(double)));

  if (!is) {
    throw std::runtime_error("Archivo truncado o incompatible");
  }
}

// Guarda el modelo completo (c1, c2, c3) en un archivo binario en `ruta`.
void iaRaya::guardar(const std::string &ruta) const {
  std::ofstream out(ruta, std::ios::binary);

  if (!out.is_open()) {
    throw std::runtime_error("No se pudo crear el archivo: " + ruta);
  }

  escribirCapa(out, c1);
  escribirCapa(out, c2);
  escribirCapa(out, c3);
}

// Codifica el tablero 6x7 (42 casillas) en un vector binario de 84 elementos:
// - Primeras 42 posiciones: 1.0 donde hay ficha propia (1), 0.0 en el resto.
// - Siguientes 42 posiciones: 1.0 donde hay ficha rival (-1), 0.0 en el resto.
std::vector<double> iaRaya::aplanar(int tabla[][C]) {
  std::vector<double> salida(F * C * 2, 0);
  for (int i = 0; i < F; i++) {
    for (int j = 0; j < C; j++) {
      salida[i * C + j] = tabla[i][j] == 1 ? 1.0 : 0.0;
    }
  }

  for (int i = 0; i < F; i++) {
    for (int j = 0; j < C; j++) {
      salida[(i * C + j) + F * C] = tabla[i][j] == -1 ? 1.0 : 0.0;
    }
  }

  return salida;
}

// Constructor desde archivo: comprueba que exista y tenga el tamaño exacto
// esperado antes de cargar los pesos y sesgos de las 3 capas.
iaRaya::iaRaya(const std::string &ruth)
    : c1({std::vector<std::vector<double>>(128, std::vector<double>(84)),
          std::vector<double>(128, 0.01)}),
      c2({std::vector<std::vector<double>>(64, std::vector<double>(128)),
          std::vector<double>(64, 0.01)}),
      c3({std::vector<std::vector<double>>(7, std::vector<double>(64)),
          std::vector<double>(7, 0.01)}) {
  std::ifstream archivo(ruth, std::ios::binary);

  if (!archivo.is_open()) {
    throw std::runtime_error("No se pudo abrir el archivo: " + ruth);
  }

  archivo.seekg(0, std::ios::end);
  if (archivo.tellg() != BYTES_MODELO) {
    throw std::runtime_error("Tamaño de archivo inesperado: " + ruth);
  }
  archivo.seekg(0, std::ios::beg);

  leerCapa(archivo, c1);
  leerCapa(archivo, c2);
  leerCapa(archivo, c3);
}

// Ejecuta el forward pass completo y devuelve las activaciones de las 3 capas.
iaRaya::Activaciones iaRaya::forward(const std::vector<double> &x) const {
  // Producto matriz-vector más sesgo para una capa: y = W * x + b.
  auto propagar = [](const Capa<double> &capa,
                     const std::vector<double> &entrada) {
    if (capa.pesos.empty() || capa.pesos[0].size() != entrada.size())
      throw std::invalid_argument("Dimensiones incompatibles");

    std::vector<double> salida(capa.pesos.size());

    for (std::size_t i = 0; i < capa.pesos.size(); ++i) {
      double suma = capa.bias[i];
      for (std::size_t j = 0; j < entrada.size(); ++j)
        suma += capa.pesos[i][j] * entrada[j];
      salida[i] = suma;
    }
    return salida;
  };

  // Función de activación ReLU: max(0, x).
  auto relu = [](std::vector<double> &v) {
    for (double &x : v)
      x = x > 0.0 ? x : 0.0;
  };

  // Función Softmax estable numéricamente (resta el máximo para evitar overflow).
  auto softmax = [](std::vector<double> &v) {
    if (v.empty())
      return;
    double maxVal = v[0];
    for (double x : v) {
      if (x > maxVal)
        maxVal = x;
    }
    double suma = 0.0;
    for (double &x : v) {
      x = std::exp(x - maxVal);
      suma += x;
    }
    for (double &x : v) {
      x /= suma;
    }
  };

  std::vector<double> h1 = propagar(c1, x);
  relu(h1);
  std::vector<double> h2 = propagar(c2, h1);
  relu(h2);
  std::vector<double> y = propagar(c3, h2);
  softmax(y);

  return {std::move(h1), std::move(h2), std::move(y)};
}

// Devuelve únicamente la distribución de probabilidad final (7 columnas).
std::vector<double> iaRaya::Salida(const std::vector<double> &x) const {
  return forward(x).y;
}

// Selecciona la columna legal (no llena) con mayor probabilidad en `salida`.
// Devuelve -1 si ninguna columna es válida.
int iaRaya::movimiento(const std::vector<double> &salida,
                       int tablero[][C]) const {
  double value = -std::numeric_limits<double>::infinity();
  int movimiento = -1;

  for (std::size_t i = 0; i < salida.size(); i++) {
    if (value < salida[i] && movPosi(tablero, static_cast<int>(i))) {
      value = salida[i];
      movimiento = static_cast<int>(i);
    }
  }

  return movimiento;
}

// Bucle de entrenamiento por self-play (la red juega contra sí misma).
// En cada partida guarda entradas, activaciones y acciones para poder aplicar
// retropropagación al conocer el ganador.
void iaRaya::Entrenar(int epoch) {
  int tablero[F][C];
  double greedy = 0.8;        // Probabilidad de elegir el mejor movimiento (1 - greedy = exploracion)
  double learningRate = 0.01; // Tasa de aprendizaje (tamaño del paso al ajustar pesos)
  double gamma = 0.95;        // Factor de descuento: da más peso a jugadas cercanas al final
  std::mt19937 gen(std::random_device{}());
  std::uniform_real_distribution<double> probDist(0.0, 1.0);

  // Crea una estructura Capa con las mismas dimensiones que `capa`, inicializada a 0,
  // para acumular los gradientes de toda la partida antes de actualizar los pesos.
  auto crearGradiente = [](const Capa<double> &capa) {
    return Capa<double>{
        std::vector<std::vector<double>>(
            capa.pesos.size(), std::vector<double>(capa.pesos[0].size(), 0.0)),
        std::vector<double>(capa.bias.size(), 0.0)};
  };

  // Aplica descenso de gradiente: W = W - escala * dW, b = b - escala * db.
  auto actualizarCapa = [](Capa<double> &capa, const Capa<double> &grad,
                           double escala) {
    for (std::size_t f = 0; f < capa.pesos.size(); ++f) {
      for (std::size_t col = 0; col < capa.pesos[f].size(); ++col) {
        capa.pesos[f][col] -= escala * grad.pesos[f][col];
      }
      capa.bias[f] -= escala * grad.bias[f];
    }
  };

  for (int i = 0; i < epoch; i++) {
    inicializar(tablero);
    std::vector<std::vector<double>> entradas;
    std::vector<Activaciones> activaciones;
    std::vector<int> acciones;
    bool game = true;
    int terminado = 0;
    while (game) {
      // 1. Codificar tablero desde la perspectiva del jugador actual (1 = propias).
      entradas.push_back(aplanar(tablero));
      activaciones.push_back(forward(entradas.back()));

      // 2. Selección epsilon-greedy: con probabilidad `greedy` explota la red;
      //    en caso contrario explora eligiendo una columna válida al azar.
      int dondeMover = -1;
      if (probDist(gen) < greedy) {
        dondeMover = movimiento(activaciones.back().y, tablero);
      } else {
        std::vector<int> validas;
        for (int col = 0; col < C; ++col) {
          if (movPosi(tablero, col)) {
            validas.push_back(col);
          }
        }
        if (!validas.empty()) {
          std::uniform_int_distribution<std::size_t> colDist(0, validas.size() - 1);
          dondeMover = validas[colDist(gen)];
        }
      }

      if (dondeMover == -1) {
        break;
      }

      // 3. Registrar acción y colocar ficha del jugador actual (true -> 1).
      acciones.push_back(dondeMover);
      mover(tablero, dondeMover, true);

      // 4. Comprobar fin de partida; si continúa, invertir el tablero para que
      //    en el siguiente turno el otro jugador sea visto como `1`.
      terminado = ganador(tablero);
      if (terminado != 0 || lleno(tablero)) {
        game = false;
      } else {
        invertir(tablero);
      }
    }

    // 5. Retropropagación (REINFORCE / Policy Gradient) al finalizar la partida.
    //    Si hubo empate (terminado == 0) o no hubo jugadas, no hay señal que aprender.
    const std::size_t numTurnos = acciones.size();
    if (terminado == 0 || numTurnos == 0) {
      continue;
    }

    // Acumuladores de gradientes para las 3 capas. Acumulamos primero sobre toda
    // la partida porque todas las activaciones guardadas se calcularon con los
    // mismos pesos iniciales de esta partida.
    Capa<double> grad1 = crearGradiente(c1);
    Capa<double> grad2 = crearGradiente(c2);
    Capa<double> grad3 = crearGradiente(c3);

    // Como el tablero se invierte en cada turno, si `terminado == 1` significa que
    // ganó quien realizó la última jugada (t = numTurnos - 1). Al retroceder turno
    // a turno, alternamos el signo (+ganador, -perdedor) y aplicamos descuento `gamma`.
    double recompensa = (terminado == 1) ? 1.0 : -1.0;

    for (std::size_t t = numTurnos; t-- > 0;) {
      const std::vector<double> &x = entradas[t];
      const std::vector<double> &h1 = activaciones[t].h1;
      const std::vector<double> &h2 = activaciones[t].h2;
      const std::vector<double> &y = activaciones[t].y;
      const int accion = acciones[t];

      // --- Capa de salida c3 (Softmax + pérdida -R * log(y[accion])) ---
      // La derivada respecto a los logits z3 es: delta3[k] = R * (y[k] - 1{k == accion}).
      // Si R > 0 (victoria), delta3[accion] < 0 -> al restarlo, sube la probabilidad de `accion`.
      // Si R < 0 (derrota),  delta3[accion] > 0 -> al restarlo, baja la probabilidad de `accion`.
      std::vector<double> delta3(c3.pesos.size(), 0.0);
      for (std::size_t k = 0; k < c3.pesos.size(); ++k) {
        double objetivo = (static_cast<int>(k) == accion) ? 1.0 : 0.0;
        delta3[k] = recompensa * (y[k] - objetivo);

        for (std::size_t j = 0; j < h2.size(); ++j) {
          grad3.pesos[k][j] += delta3[k] * h2[j];
        }
        grad3.bias[k] += delta3[k];
      }

      // --- Segunda capa oculta c2 (ReLU) ---
      // Propagamos el error hacia atrás multiplicando por W3^T y por la derivada
      // de ReLU (1 si la neurona estuvo activa h2[j] > 0, y 0 en caso contrario).
      std::vector<double> delta2(c2.pesos.size(), 0.0);
      for (std::size_t j = 0; j < c2.pesos.size(); ++j) {
        if (h2[j] <= 0.0) {
          continue; // Derivada de ReLU es 0: esta neurona no contribuye al gradiente.
        }
        double suma = 0.0;
        for (std::size_t k = 0; k < c3.pesos.size(); ++k) {
          suma += c3.pesos[k][j] * delta3[k];
        }
        delta2[j] = suma;

        for (std::size_t m = 0; m < h1.size(); ++m) {
          grad2.pesos[j][m] += delta2[j] * h1[m];
        }
        grad2.bias[j] += delta2[j];
      }

      // --- Primera capa oculta c1 (ReLU) ---
      // Mismo proceso: propagamos delta2 a través de W2^T y la derivada de ReLU en h1.
      for (std::size_t m = 0; m < c1.pesos.size(); ++m) {
        if (h1[m] <= 0.0) {
          continue;
        }
        double suma = 0.0;
        for (std::size_t j = 0; j < c2.pesos.size(); ++j) {
          suma += c2.pesos[j][m] * delta2[j];
        }

        for (std::size_t n = 0; n < x.size(); ++n) {
          grad1.pesos[m][n] += suma * x[n];
        }
        grad1.bias[m] += suma;
      }

      // El turno anterior perteneció al rival: invertimos signo y aplicamos descuento.
      recompensa *= -gamma;
    }

    // 6. Aplicar el ajuste promediando el gradiente entre los turnos de la partida.
    const double escala = learningRate / static_cast<double>(numTurnos);
    actualizarCapa(c1, grad1, escala);
    actualizarCapa(c2, grad2, escala);
    actualizarCapa(c3, grad3, escala);
  }
}