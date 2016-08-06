/**
 *  \brief  File defining NLib's error-handling functions.
 *  \file   NLibError.h
 *  \author Lennard Gaeher
 *  \date   15/05/2016
 *
 *  You can set own functions that will be called if an error occurred.
 *  The standard error-handler will output the error message to stderr and then continue the program.
 */

#ifndef NLIBERROR_H_INCLUDED
#define NLIBERROR_H_INCLUDED

#include <stdio.h>
#include <glib.h>

#ifdef __cplusplus
extern "C" {
#endif 

/** \brief  Type definition for NLib's error handlers.
 *
 *  \param  error   A string describing the error. Has to be freed with g_free() by the handler.
 *  \return void
 */
typedef void (*NLibErrorCallbackFunc)(char *error);

/** \brief Sets NLib's error handler.
 *
 *  \param handler  Function pointer to the new error handler.
 *  \return void
 */
void nlib_set_error_handler(NLibErrorCallbackFunc handler);

/** \brief  Function called by the NLib-classes if an error occurred. Calls the appropriate error handler.
 *
 *  \param  error_str   A string describing the error. Has to be allocated with g_malloc and will be freed with g_free() by the error handler.
 *  \return void
 */
void nlib_on_error(char *error_str);

/** \brief  NLib's default error handler.
 *
 *  The error will be output to stderr, then the program will continue running normally.
 *
 *  \param  error_str   A string describing the error. Will be freed with g_free() by the handler.
 *  \return void
 */
void nlib_default_error_handler(char *error_str);

#ifdef __cplusplus
}
#endif 
#endif // NLIBERROR_H_INCLUDED
