#include "NLibError.h"

/// local function pointer containing the currently-set error handler
NLibErrorCallbackFunc error_func = 0;

/** \brief Sets NLib's error handler.
 *
 *  \param handler  Function pointer to the new error handler.
 *  \return void
 */
void nlib_set_error_handler(NLibErrorCallbackFunc handler)
{
    error_func = handler;
}

/** \brief  Function called by the NLib-classes if an error occurred. Calls the appropriate error handler.
 *
 *  \param  error_str   A string describing the error. Has to be allocated with g_malloc and will be freed with g_free() by the error handler.
 *  \return void
 */
void nlib_on_error(char *error_str)
{
    error_func(error_str);
}

/** \brief  NLib's default error handler.
 *
 *  The error will be output to stderr, then the program will continue running normally.
 *
 *  \param  error_str   A string describing the error. Will be freed with g_free() by the handler.
 *  \return void
 */
void nlib_default_error_handler(char *error_str)
{
    fprintf(stderr, "%s\n", error_str);
    g_free(error_str);
}
