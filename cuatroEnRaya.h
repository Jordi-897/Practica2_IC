#pragma once

#define F 6
#define C 7

/*
 * comprobacionH / comprobacionV
 * ------------------------------
 * Comprueba si hay 4 en raya horizontales o verticales.
 * Devuelve:
 *   1 → gana jugador 'o'
 *  -1 → gana jugador 'x'
 *   0 → nadie gana
 */
int comprobacionH(int tablero[][C]);
int comprobacionV(int tablero[][C]);

/*
 * movPosi
 * -------
 * Comprueba si se puede colocar una ficha en la columna indicada.
 */
bool movPosi(int tablero[][C], int movimiento);

/*
 * ganador
 * -------
 * Comprueba si hay un ganador:
 *   - Horizontal
 *   - Vertical
 *   - Diagonales ↘ y ↙
 */
int ganador(int tablero[][C]);

/*
 * inicializar
 * -----------
 * Pone todo el tablero a 0.
 */
void inicializar(int tablero[][C]);

/*
 * mover
 * -----
 * Coloca una ficha en la columna indicada.
 * jugador = true → 'o' (1)
 * jugador = false → 'x' (-1)
 */
void mover(int tablero[][C], int movimiento, bool jugador);

/*
 * lleno
 * -----
 * Comprueba si el tablero está completamente lleno.
 */
bool lleno(int tablero[][C]);

/*
 * invertir
 * --------
 * Invierte las fichas del tablero (1 <-> -1) para cambiar de perspectiva.
 */
void invertir(int tablero[][C]);
