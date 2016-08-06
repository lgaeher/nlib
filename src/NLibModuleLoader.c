#include "NLibModuleLoader.h"
#include <dlfcn.h>

/** 
 * \brief  Static structure containing information related to the currently-loaded modules.
 */
struct _ModuleData
{
    GList *layer_modules;                   ///< A list containing NLibLayerModuleMetaStore*-elements
    uint_fast32_t layer_module_counter;     ///< Counter used to assign IDs to modules
    
    GList *activation_modules;
    uint_fast32_t activation_module_counter; 
    
    GList *cost_modules;
    uint_fast32_t cost_module_counter;
} module_data;

/** 
 *  \brief  A structure containing the metadata of a layer module.
 */
typedef struct _NLibLayerModuleMetaStore
{
    const char *name;                           ///< String containing the module's unique name.
    const char *identifier;                     ///< The module's identifier (used in xml-files, for example). Two modules (differing by their use of CUDA) can have the same identifier.
    uint_fast32_t id;                           ///< The module's unique ID.
    bool supports_in;                           ///< true if the module can be used as an input layer.
    bool supports_out;                          ///< true if the module can be used as an output layer.
    bool uses_cuda;                             ///< true if the module uses CUDA.
    void *dlhandle;                             ///< The POSIX-dl-handle of the module.
    
    NLibLayerModuleInitFunc init;               ///< Pointer to the module's constructor.
    NLibLayerModuleXmlInitFunc xml_init;        ///< Pointer to the module's xml-constructor.
} NLibLayerModuleMetaStore;

/** 
 *  \brief  A structure containing the metadata of an activation module.
 */
typedef struct _NLibActivationModuleMetaStore
{
    const char *name;                           ///< String containing the module's unique name.
    const char *identifier;                     ///< The module's identifier (used in xml-files, for example). Two modules (differing by their use of CUDA) can have the same identifier.
    uint_fast32_t id;                           ///< The module's unique ID.
    bool uses_cuda;                             ///< true if the module uses CUDA.
    void *dlhandle;                             ///< The POSIX-dl-handle of the module.
    NLibActivationModuleFunc activation;
    NLibActivationModuleDerivative derivative;
} NLibActivationModuleMetaStore;

/** 
 *  \brief  A structure containing the metadata of a cost module.
 */
typedef struct _NLibCostModuleMetaStore
{
    const char *name;                           ///< String containing the module's unique name.
    const char *identifier;                     ///< The module's identifier (used in xml-files, for example). Two modules (differing by their use of CUDA) can have the same identifier.
    uint_fast32_t id;                           ///< The module's unique ID.
    bool uses_cuda;                             ///< true if the module uses CUDA.
    void *dlhandle;                             ///< The POSIX-dl-handle of the module.
    NLibCostModuleOutputError output_error;
} NLibCostModuleMetaStore;

/** \brief  Initializes the ModuleLoader. This is done automatically by nlib_init().
 *  
 *  \return void
 */
void nlib_module_loader_init()
{
    module_data = (struct _ModuleData){NULL, 0, NULL, 0, NULL, 0};
}

/** \brief  Exits the ModuleLoader, unloads all modules and frees resources.
 * 
 *  \return void
 */
void nlib_module_loader_exit()
{
    nlib_module_loader_unload_all_layers();
    nlib_module_loader_unload_all_activation_funcs();
    nlib_module_loader_unload_all_cost_funcs();
}

uint_fast32_t nlib_module_loader_load_activation_func(const char *filename)
{
    if(filename == NULL)
        return 0;
    if(module_data.activation_module_counter == UINT_FAST32_MAX)
    {
        //TODO: throw error
        return 0;
    }
    
    void *handle = dlopen(filename, RTLD_LAZY | RTLD_GLOBAL);
    if(handle != NULL)
    {
        NLibActivationModuleMetaDef* (*get_meta)(void) = (NLibActivationModuleMetaDef* (*)()) dlsym(handle, "nlib_activation_module_get_meta_def");
        if(get_meta == NULL)
            return 0;
        
        NLibActivationModuleMetaDef *meta_data = get_meta();
        if(meta_data->name == NULL || meta_data->identifier == NULL)
            return 0;
        
        NLibActivationModuleMetaStore *new_module = g_new(NLibActivationModuleMetaStore, 1);
        //TODO: unique name
        new_module->name = meta_data->name;
        new_module->identifier = meta_data->identifier;
        new_module->uses_cuda = meta_data->uses_cuda;
        new_module->dlhandle = handle;
        new_module->id = ++module_data.activation_module_counter;
        new_module->activation = meta_data->activation;
        new_module->derivative = meta_data->derivative;
        
        module_data.activation_modules = g_list_append(module_data.activation_modules, new_module);
        return new_module->id;
    }
    else return 0;
}

static void nlib_module_loader_unload_activation_func(NLibActivationModuleMetaStore *module)
{
    dlclose(module->dlhandle);
    g_free(module);
}

void nlib_module_loader_unload_all_activation_funcs()
{
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        nlib_module_loader_unload_activation_func((NLibActivationModuleMetaStore*) curr_node->data);
        curr_node = curr_node->next;
        if(curr_node)
            module_data.activation_modules = g_list_delete_link(module_data.activation_modules, curr_node->prev);
    }
    g_list_free(module_data.activation_modules);
}

void nlib_module_loader_unload_activation_func_by_name(const char *name)
{
    if(name == NULL)
        return;
    
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        if(!strcmp(name, ((NLibActivationModuleMetaStore*)curr_node->data)->name))
        {
            nlib_module_loader_unload_activation_func((NLibActivationModuleMetaStore*) curr_node->data);
            module_data.activation_modules = g_list_delete_link(module_data.activation_modules, curr_node);
            return;
        }
        curr_node = curr_node->next;
    }
}

void nlib_module_loader_unload_activation_func_by_id(uint_fast32_t id)
{
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        if(((NLibActivationModuleMetaStore*)curr_node->data)->id == id)
        {
            nlib_module_loader_unload_activation_func((NLibActivationModuleMetaStore*) curr_node->data);
            module_data.activation_modules = g_list_delete_link(module_data.activation_modules, curr_node);
            return;
        }
        curr_node = curr_node->next;
    }
}

uint_fast32_t nlib_module_loader_activation_func_get_id_by_identifier(const char *identifier, bool use_cuda)
{
    if(identifier == NULL)
        return 0;
    
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        if(!strcmp(identifier, ((NLibActivationModuleMetaStore*)curr_node->data)->identifier) && ((NLibActivationModuleMetaStore*)curr_node->data)->uses_cuda == use_cuda)
            return ((NLibActivationModuleMetaStore*)curr_node->data)->id;
        curr_node = curr_node->next;
    }
    
    return 0;
}

const char *nlib_module_loader_activation_func_get_identifier_by_id(uint_fast32_t id)
{
    if(id == 0)
        return NULL;
    
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        if(((NLibActivationModuleMetaStore*)curr_node->data)->id == id)
            return ((NLibActivationModuleMetaStore*)curr_node->data)->identifier;
        curr_node = curr_node->next;
    }
    
    return NULL;
}

NLibActivationModuleFunc *nlib_module_loader_get_activation_func_by_id(uint_fast32_t id)
{
    if(id == 0)
        return NULL;
    
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        if(((NLibActivationModuleMetaStore*)curr_node->data)->id == id)
            return &((NLibActivationModuleMetaStore*)curr_node->data)->activation;
        curr_node = curr_node->next;
    }
    
    return NULL;
}

NLibActivationModuleDerivative *nlib_module_loader_get_activation_derivative_by_id(uint_fast32_t id)
{
    if(id == 0)
        return NULL;
    
    GList *curr_node = module_data.activation_modules;
    while(curr_node)
    {
        if(((NLibActivationModuleMetaStore*)curr_node->data)->id == id)
            return &((NLibActivationModuleMetaStore*)curr_node->data)->derivative;
        curr_node = curr_node->next;
    }
    
    return NULL;
}

uint_fast32_t nlib_module_loader_load_cost_func(const char *filename)
{
    if(filename == NULL)
        return 0;
    if(module_data.cost_module_counter == UINT_FAST32_MAX)
    {
        //TODO: throw error
        return 0;
    }
    
    void *handle = dlopen(filename, RTLD_LAZY | RTLD_GLOBAL);
    if(handle != NULL)
    {
        NLibCostModuleMetaDef* (*get_meta)(void) = (NLibCostModuleMetaDef* (*)()) dlsym(handle, "nlib_cost_module_get_meta_def");
        if(get_meta == NULL)
            return 0;
        
        NLibCostModuleMetaDef *meta_data = get_meta();
        if(meta_data->name == NULL || meta_data->identifier == NULL)
            return 0;
        
        NLibCostModuleMetaStore *new_module = g_new(NLibCostModuleMetaStore, 1);
        //TODO: unique name
        new_module->name = meta_data->name;
        new_module->identifier = meta_data->identifier;
        new_module->uses_cuda = meta_data->uses_cuda;
        new_module->dlhandle = handle;
        new_module->id = ++module_data.cost_module_counter;
        new_module->output_error = meta_data->output_error;
        
        module_data.cost_modules = g_list_append(module_data.cost_modules, new_module);
        return new_module->id;
    }
    else return 0;
}

static void nlib_module_loader_unload_cost_func(NLibCostModuleMetaStore *module)
{
    dlclose(module->dlhandle);
    g_free(module);
}

void nlib_module_loader_unload_all_cost_funcs()
{
    GList *curr_node = module_data.cost_modules;
    while(curr_node)
    {
        nlib_module_loader_unload_cost_func((NLibCostModuleMetaStore*) curr_node->data);
        curr_node = curr_node->next;
        if(curr_node)
            module_data.cost_modules = g_list_delete_link(module_data.cost_modules, curr_node->prev);
    }
    g_list_free(module_data.cost_modules);
}

void nlib_module_loader_unload_cost_func_by_name(const char *name)
{
    if(name == NULL)
        return;
    
    GList *curr_node = module_data.cost_modules;
    while(curr_node)
    {
        if(!strcmp(name, ((NLibCostModuleMetaStore*)curr_node->data)->name))
        {
            nlib_module_loader_unload_cost_func((NLibCostModuleMetaStore*) curr_node->data);
            module_data.cost_modules = g_list_delete_link(module_data.cost_modules, curr_node);
            return;
        }
        curr_node = curr_node->next;
    }
}

void nlib_module_loader_unload_cost_func_by_id(uint_fast32_t id)
{
    GList *curr_node = module_data.cost_modules;
    while(curr_node)
    {
        if(((NLibCostModuleMetaStore*)curr_node->data)->id == id)
        {
            nlib_module_loader_unload_cost_func((NLibCostModuleMetaStore*) curr_node->data);
            module_data.cost_modules = g_list_delete_link(module_data.cost_modules, curr_node);
            return;
        }
        curr_node = curr_node->next;
    }
}

uint_fast32_t nlib_module_loader_cost_func_get_id_by_identifier(const char *identifier, bool use_cuda)
{
    if(identifier == NULL)
        return 0;
    
    GList *curr_node = module_data.cost_modules;
    while(curr_node)
    {
        if(!strcmp(identifier, ((NLibCostModuleMetaStore*)curr_node->data)->identifier) && ((NLibCostModuleMetaStore*)curr_node->data)->uses_cuda == use_cuda)
            return ((NLibCostModuleMetaStore*)curr_node->data)->id;
        curr_node = curr_node->next;
    }
    
    return 0;
}

const char *nlib_module_loader_cost_func_get_identifier_by_id(uint_fast32_t id)
{
    if(id == 0)
        return NULL;
    
    GList *curr_node = module_data.cost_modules;
    while(curr_node)
    {
        if(((NLibCostModuleMetaStore*)curr_node->data)->id == id)
            return ((NLibCostModuleMetaStore*)curr_node->data)->identifier;
        curr_node = curr_node->next;
    }
    return NULL;
}

NLibCostModuleOutputError *nlib_module_loader_get_cost_output_error_by_id(uint_fast32_t id)
{
    if(id == 0)
        return NULL;
    
    GList *curr_node = module_data.cost_modules;
    while(curr_node)
    {
        if(((NLibCostModuleMetaStore*)curr_node->data)->id == id)
            return &((NLibCostModuleMetaStore*)curr_node->data)->output_error;
        curr_node = curr_node->next;
    }
    return NULL;
}


/** \brief  Loads a layer-module.
 * 
 *          A layer module must contain a correctly implemented nlib_layer_module_get_meta_def()-function.
 *  
 *  \param  filename    Path to the library, or name of the library if it is in standard library-directories or in LD_LIBRARY_PATH.
 *  \return             The module's unique ID.
 */
uint_fast32_t nlib_module_loader_load_layer(const char *filename)
{
    if(filename == NULL)
        return 0;
    if(module_data.layer_module_counter == UINT_FAST32_MAX)
    {
        //TODO: throw error
        return 0;
    }
    
    void *handle = dlopen(filename, RTLD_LAZY | RTLD_GLOBAL);
    if(handle != NULL)
    {
        NLibLayerModuleMetaDef* (*get_meta)(void) = (NLibLayerModuleMetaDef* (*)()) dlsym(handle, "nlib_layer_module_get_meta_def");
        if(get_meta == NULL)
            return 0;
        
        NLibLayerModuleMetaDef *meta_data = get_meta();
        if(meta_data->name == NULL || meta_data->identifier == NULL)
            return 0;
        
        NLibLayerModuleMetaStore *new_module = g_new(NLibLayerModuleMetaStore, 1);
        //TODO: unique name
        new_module->name = meta_data->name;
        new_module->identifier = meta_data->identifier;
        new_module->supports_in = meta_data->supports_in;
        new_module->supports_out = meta_data->supports_out;
        new_module->uses_cuda = meta_data->uses_cuda;
        new_module->dlhandle = handle;
        new_module->init = meta_data->init;
        new_module->xml_init = meta_data->xml_init;
        new_module->id = ++module_data.layer_module_counter;
        
        module_data.layer_modules = g_list_append(module_data.layer_modules, new_module);
        return new_module->id;
    }
    else return 0;
}

/** \brief  Internal function to unload a layer-module.
 *  
 *  \param  module  A module described by an NLibLayerModuleMetaStore.
 *  \return void
 */
static void nlib_module_loader_unload_layer(NLibLayerModuleMetaStore *module)
{
    dlclose(module->dlhandle);
    g_free(module);
}

/** \brief  Unloads all loaded layer modules.
 * 
 *  \return void
 */
void nlib_module_loader_unload_all_layers()
{
    GList *curr_node = module_data.layer_modules;
    while(curr_node)
    {
        nlib_module_loader_unload_layer((NLibLayerModuleMetaStore*) curr_node->data);
        curr_node = curr_node->next;
        if(curr_node)
            module_data.layer_modules = g_list_delete_link(module_data.layer_modules, curr_node->prev);
    }
    g_list_free(module_data.layer_modules);
}

/** \brief  Unloads a layer-module given by it's name.
 * 
 *  \param  name    The module's unique name.
 *  \return void
 */  
void nlib_module_loader_unload_layer_by_name(const char *name)
{
    if(name == NULL)
        return;
    
    GList *curr_node = module_data.layer_modules;
    while(curr_node)
    {
        if(!strcmp(name, ((NLibLayerModuleMetaStore*)curr_node->data)->name))
        {
            nlib_module_loader_unload_layer((NLibLayerModuleMetaStore*) curr_node->data);
            module_data.layer_modules = g_list_delete_link(module_data.layer_modules, curr_node);
            return;
        }
        curr_node = curr_node->next;
    }
}

/** \brief  Unloads a layer-module given by it's ID.
 * 
 *  \param  id  The module's unique ID (which has been returned by nlib_module_loader_load_layer()).
 *  \return void
 */  
void nlib_module_loader_unload_layer_by_id(uint_fast32_t id)
{
    GList *curr_node = module_data.layer_modules;
    while(curr_node)
    {
        if(((NLibLayerModuleMetaStore*)curr_node->data)->id == id)
        {
            nlib_module_loader_unload_layer((NLibLayerModuleMetaStore*) curr_node->data);
            module_data.layer_modules = g_list_delete_link(module_data.layer_modules, curr_node);
            return;
        }
        curr_node = curr_node->next;
    }
}

/** \brief  Returns a layer-module's ID given it's name.
 * 
 *  \param  name    The module's unique name.
 *  \return         The module's unique ID.
 */
uint_fast32_t nlib_module_loader_layer_get_id_by_name(const char *name)
{
    if(name == NULL)
        return 0;
    
    GList *curr_node = module_data.layer_modules;
    while(curr_node)
    {
        if(!strcmp(name, ((NLibLayerModuleMetaStore*)curr_node->data)->name))
            return ((NLibLayerModuleMetaStore*)curr_node->data)->id;
        curr_node = curr_node->next;
    }
    
    return 0;
}

/** \brief  Returns the xml-init-function of a loaded layer-module given it's identifier and the information whether it should use CUDA or not.
 * 
 *  \param  identifier  The module's identifier.
 *  \param  use_cuda    true if the layer should use CUDA.
 *  \return             An NLibLayerModuleXmlInitFunc pointer.
 */
NLibLayerModuleXmlInitFunc nlib_module_loader_layer_get_xml_init_by_identifier(const char *identifier, bool use_cuda)
{
    if(identifier == NULL)
        return NULL;
    
    GList *curr_node = module_data.layer_modules;
    while(curr_node)
    {
        if(!strcmp(identifier, ((NLibLayerModuleMetaStore*)curr_node->data)->identifier) && ((NLibLayerModuleMetaStore*)curr_node->data)->uses_cuda == use_cuda)
            return ((NLibLayerModuleMetaStore*)curr_node->data)->xml_init;
        curr_node = curr_node->next;
    }
    
    return NULL;
}

/** \brief  Returns the init-function of a loaded layer-module given it's identifier and the information whether it should use CUDA or not.
 * 
 *  \param  identifier  The module's identifier.
 *  \param  use_cuda    true if the layer should use CUDA.
 *  \return             An NLibLayerModuleInitFunc pointer. The actual parameter list is different for every module and is unknown by the module system.
 *                      Thus, this function is only useful if the targeted module is known at compile-time.
 */
NLibLayerModuleInitFunc nlib_module_loader_layer_get_init_by_identifier(const char *identifier, bool use_cuda)
{
    if(identifier == NULL)
        return NULL;
    
    GList *curr_node = module_data.layer_modules;
    while(curr_node)
    {
        if(!strcmp(identifier, ((NLibLayerModuleMetaStore*)curr_node->data)->identifier) && 
            ((NLibLayerModuleMetaStore*)curr_node->data)->uses_cuda == use_cuda)
            return ((NLibLayerModuleMetaStore*)curr_node->data)->init;
        curr_node = curr_node->next;
    }
    
    return NULL;
}
