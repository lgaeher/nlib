/**
 *  \brief  The NLibModuleLoader is responsible for loading NLib-modules at runtime and managing them.
 *  \file   NLibModuleLoader.h
 *  \author Lennard Gaeher
 *  \date   25/06/2016
 *
 *  Currently, the ModuleLoader can load layer modules. 
 *  The ModuleLoader manages those modules and can return pointers to certain functions provided by the modules.
 *  It is optimized to prevent additional overhead after loading the module.
 */

#ifndef NLIB_MODULE_LOADER_H_INCLUDED
#define NLIB_MODULE_LOADER_H_INCLUDED

#include "NLibLayer.h"
#include <libxml2/libxml/encoding.h>
#include <libxml2/libxml/xmlwriter.h>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif 

///Function pointer type for layer module constructors. Unknown parameter list. 
typedef NLibLayer* (*NLibLayerModuleInitFunc)();
///Function pointer type for layer module xml constructors.
typedef NLibLayer* (*NLibLayerModuleXmlInitFunc)(xmlDocPtr doc, xmlNodePtr layer_node, NLibLayer *prev_layer, GError **error);

typedef void (*NLibActivationModuleFuncNoCuda)(gsl_vector*, gsl_vector*, uint_fast32_t, uint_fast32_t);
typedef void (*NLibActivationModuleDerivativeNoCuda)(gsl_vector*, gsl_vector*, gsl_vector*, uint_fast32_t, uint_fast32_t);
typedef void (*NLibCostModuleOutputErrorNoCuda)(gsl_vector*, gsl_vector*, gsl_vector*, gsl_vector*, NLibActivationModuleDerivativeNoCuda, uint_fast32_t, uint_fast32_t);

#ifdef USE_CUDNN
typedef void (*NLibActivationModuleFuncCuda)(cublasHandle_t, DATA_TYPE*, DATA_TYPE*, uint_fast32_t, uint_fast32_t);
typedef void (*NLibActivationModuleDerivativeCuda)(cublasHandle_t, DATA_TYPE*, DATA_TYPE*, DATA_TYPE*, uint_fast32_t, uint_fast32_t);
typedef void (*NLibCostModuleOutputErrorCuda)(cublasHandle_t, DATA_TYPE*, DATA_TYPE*, DATA_TYPE*s, DATA_TYPE*, NLibActivationModuleDerivativeCuda, uint_fast32_t, uint_fast32_t);
#endif

typedef union
{
    NLibActivationModuleFuncNoCuda nocuda;
    #ifdef USE_CUDNN
    NLibActivationModuleFuncCuda cuda;
    #endif
} NLibActivationModuleFunc;

typedef union
{
    NLibActivationModuleDerivativeNoCuda nocuda;
    #ifdef USE_CUDNN
    NLibActivationModuleDerivativeCuda cuda;
    #endif
} NLibActivationModuleDerivative;

typedef union
{
    NLibCostModuleOutputErrorNoCuda nocuda;
    #ifdef USE_CUDNN
    NLibCostModuleOutputErrorCuda cuda;
    #endif
} NLibCostModuleOutputError;

/** \brief  A structure containing the metadata of a layer module.
 * 
 *          Every layer module must implement the function nlib_layer_module_get_meta_def() returning a newly allocated struct of this type.
 */
typedef struct _NLibLayerModuleMetaDef
{
    const char *name;                           ///< String containing the module's unique name.
    const char *identifier;                     ///< The module's identifier (used in xml-files, for example). Two modules (differing by their use of CUDA) can have the same identifier.
    bool supports_in;                           ///< true if the module can be used as an input layer.
    bool supports_out;                          ///< true if the module can be used as an output layer.
    bool uses_cuda;                             ///< true if the module uses CUDA.
    NLibLayerModuleInitFunc init;               ///< Pointer to the module's constructor.
    NLibLayerModuleXmlInitFunc xml_init;        ///< Pointer to the module's xml-constructor.
} NLibLayerModuleMetaDef;

typedef struct _NLibActivationModuleMetaDef
{
    const char *name;                           ///< String containing the module's unique name.
    const char *identifier;                     ///< The module's identifier (used in xml-files, for example). Two modules (differing by their use of CUDA) can have the same identifier.
    bool uses_cuda;                             ///< true if the module uses CUDA.
    NLibActivationModuleFunc activation;
    NLibActivationModuleDerivative derivative;
} NLibActivationModuleMetaDef;

typedef struct _NLibCostModuleMetaDef
{
    const char *name;                           ///< String containing the module's unique name.
    const char *identifier;                     ///< The module's identifier (used in xml-files, for example). Two modules (differing by their use of CUDA) can have the same identifier.
    bool uses_cuda;                             ///< true if the module uses CUDA.
    NLibCostModuleOutputError output_error;
} NLibCostModuleMetaDef;

/** \brief  Initializes the ModuleLoader. This is done automatically by nlib_init().
 *  
 *  \return void
 */
void nlib_module_loader_init();

/** \brief  Exits the ModuleLoader, unloads all modules and frees resources.
 * 
 *  \return void
 */
void nlib_module_loader_exit();

/** \brief  Loads a layer-module.
 * 
 *          A layer module must contain a correctly implemented nlib_layer_module_get_meta_def()-function.
 *  
 *  \param  filename    Path to the library, or name of the library if it is in standard library-directories or in LD_LIBRARY_PATH.
 *  \return             The module's unique ID.
 */
uint_fast32_t nlib_module_loader_load_layer(const char *filename);

/** \brief  Unloads all loaded layer modules.
 * 
 *  \return void
 */
void nlib_module_loader_unload_all_layers();

/** \brief  Unloads a layer-module given by it's name.
 * 
 *  \param  name    The module's unique name.
 *  \return void
 */  
void nlib_module_loader_unload_layer_by_name(const char *name);

/** \brief  Unloads a layer-module given by it's ID.
 * 
 *  \param  id  The module's unique ID (which has been returned by nlib_module_loader_load_layer()).
 *  \return void
 */  
void nlib_module_loader_unload_layer_by_id(uint_fast32_t id);

/** \brief  Returns a layer-module's ID given it's name.
 * 
 *  \param  name    The module's unique name.
 *  \return         The module's unique ID.
 */
uint_fast32_t nlib_module_loader_layer_get_id_by_name(const char *name);

/** \brief  Returns the xml-init-function of a loaded layer-module given it's identifier and the information whether it should use CUDA or not.
 * 
 *  \param  identifier  The module's identifier.
 *  \param  use_cuda    true if the layer should use CUDA.
 *  \return             An NLibLayerModuleXmlInitFunc pointer.
 */
NLibLayerModuleXmlInitFunc nlib_module_loader_layer_get_xml_init_by_identifier(const char *identifier, bool use_cuda);

/** \brief  Returns the init-function of a loaded layer-module given it's identifier and the information whether it should use CUDA or not.
 * 
 *  \param  identifier  The module's identifier.
 *  \param  use_cuda    true if the layer should use CUDA.
 *  \return             An NLibLayerModuleInitFunc pointer. The actual parameter list is different for every module and is unknown by the module system.
 *                      Thus, this function is only useful if the targeted module is known at compile-time.
 */
NLibLayerModuleInitFunc nlib_module_loader_layer_get_init_by_identifier(const char *identifier, bool use_cuda);

uint_fast32_t nlib_module_loader_load_activation_func(const char *filename);

void nlib_module_loader_unload_all_activation_funcs();
void nlib_module_loader_unload_activation_func_by_name(const char *name);
void nlib_module_loader_unload_activation_func_by_id(uint_fast32_t id);

uint_fast32_t nlib_module_loader_activation_func_get_id_by_identifier(const char *identifier, bool use_cuda);
const char *nlib_module_loader_activation_func_get_identifier_by_id(uint_fast32_t id);
NLibActivationModuleFunc *nlib_module_loader_get_activation_func_by_id(uint_fast32_t id);
NLibActivationModuleDerivative *nlib_module_loader_get_activation_derivative_by_id(uint_fast32_t id);


uint_fast32_t nlib_module_loader_load_cost_func(const char *filename);

void nlib_module_loader_unload_all_cost_funcs();
void nlib_module_loader_unload_cost_func_by_name(const char *name);
void nlib_module_loader_unload_cost_func_by_id(uint_fast32_t id);

uint_fast32_t nlib_module_loader_cost_func_get_id_by_identifier(const char *identifier, bool use_cuda);
const char *nlib_module_loader_cost_func_get_identifier_by_id(uint_fast32_t id);
NLibCostModuleOutputError *nlib_module_loader_get_cost_output_error_by_id(uint_fast32_t id);

#ifdef __cplusplus
}
#endif 
#endif //NLIB_MODULE_LOADER_H_INCLUDED
