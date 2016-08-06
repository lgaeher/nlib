/**
 *  \brief  NLibs's primary header file.
 *  \file   NLibMain.h
 *  \author Lennard Gaeher
 *  \date   15/04/2016
 *
 * 
 *  Includes all NLib-Classes and provides functions to initialize and exit NLib.
 *  NLib stands for NeuralLibrary.
 */

#ifndef NLIB_MAIN_H_INCLUDED
#define NLIB_MAIN_H_INCLUDED

#include "NLibDataset.h"
#include "NLibNetwork.h"
#include "NLibNetworkCommittee.h"
#include "NLibModuleLoader.h"
#include "NLibError.h"

#ifdef __cplusplus
extern "C" {
#endif 

/** \brief  Initializes the NLib for neural networks.
 *          After using NLib, nlib_exit() should be called to finalize all memory used by NLib.
 *
 *  \return void
 */
void nlib_init()
{
    nlib_set_error_handler(&nlib_default_error_handler);
    nlib_module_loader_init();
}

/** \brief  Exits the NLib and finalizes all memory used by it.
 *
 *  \return void
 */
void nlib_exit()
{
     nlib_module_loader_exit();
}

#ifdef __cplusplus
}
#endif 
#endif // NLIB_MAIN_H_INCLUDED
