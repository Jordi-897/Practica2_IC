#pragma once
#include <iostream>
#include <string>
#include <vector>
#include "cuatroEnRaya.h"

template<typename T>
struct Capa{
    std::vector<std::vector<T>> pesos;
    std::vector<T> bias;
};


class iaRaya
{
private:
    Capa<double> c1;
    Capa<double> c2;
    Capa<double> c3;

    void inicializador(Capa<double>&);
    static void escribirCapa(std::ostream&, const Capa<double>&);
    static void leerCapa(std::istream&, Capa<double>&);
    static std::vector<double> aplanar(int tablero[][C]);
public:
    iaRaya();
    iaRaya(const std::string &ruth);
    ~iaRaya();

    int movimiento(const std::vector<double>&, int tablero[][C])const;
    std::vector<double> Salida(const std::vector<double>&) const;

    void Entrenar(int epoch);
    void Entrenar(int epoch, const iaRaya&);

    void guardar(const std::string&) const;

    friend std::ostream& operator<<(std::ostream& o, const iaRaya&);
};
