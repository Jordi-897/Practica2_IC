#include "iaRaya.hpp"
#include <random>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <stdexcept>

namespace {
constexpr std::streamoff BYTES_MODELO =
    static_cast<std::streamoff>((128 * 84 + 128 + 64 * 128 + 64 + 7 * 64 + 7) *
                                sizeof(double));
}

iaRaya::iaRaya(): 
c1({std::vector<std::vector<double>>(128, std::vector<double>(84)), std::vector<double>(128, 0.01)}), 
c2({std::vector<std::vector<double>>(64, std::vector<double>(128)), std::vector<double>(64, 0.01)}),
c3({std::vector<std::vector<double>>(7, std::vector<double>(64)), std::vector<double>(7, 0.01)})
{
    inicializador(c1);
    inicializador(c2);
    inicializador(c3);
}

iaRaya::~iaRaya() = default;


void iaRaya::inicializador(Capa<double>& capa){
    std::random_device rd;
    std::mt19937 gen(rd());

    double stddev = std::sqrt(2.0 / static_cast<double>(capa.pesos.size()));

    std::normal_distribution<double> dist(0.0, stddev);

    for (std::size_t i = 0; i < capa.pesos.size(); i++){
        for (std::size_t j = 0; j < capa.pesos[0].size(); j++){
            capa.pesos[i][j] = dist(gen);
        }
    }
}


void iaRaya::escribirCapa(std::ostream& os, const Capa<double>& capa){
    for (const auto& fila : capa.pesos){
        os.write(reinterpret_cast<const char*>(fila.data()),
                 static_cast<std::streamsize>(fila.size() * sizeof(double)));
    }

    os.write(reinterpret_cast<const char*>(capa.bias.data()),
             static_cast<std::streamsize>(capa.bias.size() * sizeof(double)));

    if (!os){
        throw std::runtime_error("Error escribiendo el modelo");
    }
}


void iaRaya::leerCapa(std::istream& is, Capa<double>& capa){
    for (auto& fila : capa.pesos){
        is.read(reinterpret_cast<char*>(fila.data()),
                static_cast<std::streamsize>(fila.size() * sizeof(double)));
    }

    is.read(reinterpret_cast<char*>(capa.bias.data()),
            static_cast<std::streamsize>(capa.bias.size() * sizeof(double)));

    if (!is){
        throw std::runtime_error("Archivo truncado o incompatible");
    }
}


void iaRaya::guardar(const std::string& ruta) const {
    std::ofstream out(ruta, std::ios::binary);

    if (!out.is_open()){
        throw std::runtime_error("No se pudo crear el archivo: " + ruta);
    }

    escribirCapa(out, c1);
    escribirCapa(out, c2);
    escribirCapa(out, c3);
}

std::vector<double> iaRaya::aplanar(int tabla[][C]){
    std::vector<double> salida(F*C*2,0);
    for(int i=0;i<F;i++){
        for(int j=0;j<C;j++){
            salida[i*C+j] = tabla[i][j]==1 ?1.0:0.0; 
        }
    }

    for(int i=0;i<F;i++){
        for(int j=0;j<C;j++){
            salida[(i*C + j) + F*C] = tabla[i][j]==-1 ?1.0:0.0;
        }
    }

    return salida;
}


iaRaya::iaRaya(const std::string& ruth):
c1({std::vector<std::vector<double>>(128, std::vector<double>(84)), std::vector<double>(128, 0.01)}), 
c2({std::vector<std::vector<double>>(64, std::vector<double>(128)), std::vector<double>(64, 0.01)}),
c3({std::vector<std::vector<double>>(7, std::vector<double>(64)), std::vector<double>(7, 0.01)})
{
    std::ifstream archivo(ruth, std::ios::binary);

    if (!archivo.is_open()){
        throw std::runtime_error("No se pudo abrir el archivo: " + ruth);
    }

    archivo.seekg(0, std::ios::end);
    if (archivo.tellg() != BYTES_MODELO){
        throw std::runtime_error("Tamaño de archivo inesperado: " + ruth);
    }
    archivo.seekg(0, std::ios::beg);

    leerCapa(archivo, c1);
    leerCapa(archivo, c2);
    leerCapa(archivo, c3);
}

std::vector<double> iaRaya::Salida(const std::vector<double>& x) const {
    auto propagar = [](const Capa<double>& capa,
                       const std::vector<double>& entrada) {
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

    auto relu = [](std::vector<double>& v) {
        for (double& x : v) x = x > 0.0 ? x : 0.0;
    };

    std::vector<double> y = propagar(c1, x);
    relu(y);
    y = propagar(c2, y);
    relu(y);
    y = propagar(c3, y);
    relu(y);

    return y;
}

int iaRaya::movimiento(const std::vector<double>& salida,int tablero[][C])const{
    auto y = salida;

    int value = -99999;
    int movimiento =-1;

    for(int i = 0; i < y.size(); i++){
        if(value < y[i] && movPosi(tablero, i)){
            value = y[i];
            movimiento = i;
        }
    }

    return movimiento;
}

void iaRaya::Entrenar(int epoch){
    int tablero[F][C];
    for(int i=0;i<epoch;i++){
        inicializar(tablero);
        std::vector<std::vector<double>> entradas;
        std::vector<std::vector<double>> Salidas;
        bool game = true;
        int iteracion=0;
        int terminado=0;
        while (game)
        {
            entradas.push_back(aplanar(tablero));
            Salidas.push_back(Salida(entradas[iteracion]));
            int dondeMover = movimiento(Salidas[iteracion],tablero);
            mover(tablero,dondeMover,true);
            
            terminado = ganador(tablero);
            if(terminado != 0 || lleno(tablero)){
                game = false;
            }else{
                invertir(tablero);
                iteracion++;
            }
        }

        
        
    }
}