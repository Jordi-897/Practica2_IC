#include "cuatroEnRaya.h"

int comprobacionH(int tablero[][C]) {
  int j1 = 0;
  int j2 = 0;
  int res = 0;
  for (int i = 0; i < F; i++) {
    j2 = 0;
    j1 = 0;
    for (int j = 0; j < C; j++) {
      if (tablero[i][j] == 1) {
        j2 = 0;
        j1 += 1;
      } else if (tablero[i][j] == -1) {
        j1 = 0;
        j2 += 1;
      } else {
        j2 = 0;
        j1 = 0;
      }

      if (j2 >= 4) {
        res = -1;
      } else if (j1 >= 4) {
        res = 1;
      }
    }
  }

  return res;
}

int comprobacionV(int tablero[][C]) {
  int j1 = 0;
  int j2 = 0;
  int res = 0;
  for (int i = 0; i < C; i++) {
    j2 = 0;
    j1 = 0;
    for (int j = 0; j < F; j++) {
      if (tablero[j][i] == 1) {
        j2 = 0;
        j1 += 1;
      } else if (tablero[j][i] == -1) {
        j1 = 0;
        j2 += 1;
      } else {
        j2 = 0;
        j1 = 0;
      }

      if (j2 >= 4) {
        res = -1;
      } else if (j1 >= 4) {
        res = 1;
      }
    }
  }

  return res;
}

bool movPosi(int tablero[][C], int movimiento) {
  bool res = false;
  if (!(movimiento < 0 || movimiento > C - 1)) {
    if (tablero[0][movimiento] == 0) {
      res = true;
    }
  }
  return res;
}

int ganador(int tablero[][C]) {
  int res = 0;
  res = comprobacionH(tablero);
  if (res == 0) {
    res = comprobacionV(tablero);
  }
  if (res == 0) {
    for (int i = 0; i < F; i++) {
      for (int j = 0; j < C; j++) {
        if (i + 3 < F && j + 3 < C) {
          if (tablero[i][j] == 1 && tablero[i + 1][j + 1] == 1 &&
              tablero[i + 2][j + 2] == 1 && tablero[i + 3][j + 3] == 1) {
            res = 1;
          } else if (tablero[i][j] == -1 && tablero[i + 1][j + 1] == -1 &&
                     tablero[i + 2][j + 2] == -1 &&
                     tablero[i + 3][j + 3] == -1) {
            res = -1;
          }
        }
        if (i + 3 < F && j - 3 > -1) {
          if (tablero[i][j] == 1 && tablero[i + 1][j - 1] == 1 &&
              tablero[i + 2][j - 2] == 1 && tablero[i + 3][j - 3] == 1) {
            res = 1;
          } else if (tablero[i][j] == -1 && tablero[i + 1][j - 1] == -1 &&
                     tablero[i + 2][j - 2] == -1 &&
                     tablero[i + 3][j - 3] == -1) {
            res = -1;
          }
        }
      }
    }
  }

  return res;
}

void inicializar(int tablero[][C]) {
  for (int i = 0; i < F; i++) {
    for (int j = 0; j < C; j++) {
      tablero[i][j] = 0;
    }
  }
}

void mover(int tablero[][C], int movimiento, bool jugador) {
  for (int i = 1; i <= F; i++) {
    if (tablero[F - i][movimiento] == 0) {
      if (jugador) {
        tablero[F - i][movimiento] = 1;
      } else {
        tablero[F - i][movimiento] = -1;
      }

      break;
    }
  }
}

bool lleno(int tablero[][C]) {
  bool cero = true;

  for (int i = 0; i < F; i++) {
    for (int j = 0; j < C; j++) {
      if (tablero[i][j] == 0) {
        cero = false;
      }
    }
  }

  return cero;
}

void invertir(int tablero[][C]) {
  for (int i = 0; i < F; i++) {
    for (int j = 0; j < C; j++) {
      tablero[i][j] = tablero[i][j] * -1;
    }
  }
}
