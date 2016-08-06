#include <stdio.h>
#include <NLibMain.h>

int main()
{
    nlib_init();
    
    nlib_module_loader_load_layer("NLibLayerFCCu.so");
    nlib_module_loader_load_layer("NLibLayerConvCu.so");
    nlib_module_loader_load_layer("NLibLayerPoolingCu.so");
    nlib_module_loader_load_layer("NLibLayerFC.so");
    nlib_module_loader_load_layer("NLibLayerConv.so");
    nlib_module_loader_load_layer("NLibLayerPooling.so");
    
    nlib_module_loader_load_activation_func("NLibSigmoidActivation.so");
    nlib_module_loader_load_activation_func("NLibSigmoidActivationCuda.so");
    nlib_module_loader_load_activation_func("NLibSoftmaxActivation.so");
    nlib_module_loader_load_activation_func("NLibSoftmaxActivationCuda.so");
    nlib_module_loader_load_activation_func("NLibSoftplusActivation.so");
    nlib_module_loader_load_activation_func("NLibSoftplusActivationCuda.so");
    nlib_module_loader_load_activation_func("NLibReLuActivation.so");
    nlib_module_loader_load_activation_func("NLibReLuActivationCuda.so");
    nlib_module_loader_load_activation_func("NLibLeakyReLuActivation.so");
    nlib_module_loader_load_activation_func("NLibLeakyReLuActivationCuda.so");
    
    nlib_module_loader_load_cost_func("NLibCrossEntropyCost.so");
    nlib_module_loader_load_cost_func("NLibCrossEntropyCostCuda.so");
    nlib_module_loader_load_cost_func("NLibQuadraticCost.so");
    nlib_module_loader_load_cost_func("NLibQuadraticCostCuda.so");
    
    NLibDataset *data_train, *data_test;
    NLibNetwork *net;
    
    //load training dataset
    if(!(data_train = nlib_dataset_new_from_idx_files("mnist_database/mnist_train.image", "mnist_database/mnist_train.label", NULL)))
        return -1;
    //load test dataset
    if(!(data_test = nlib_dataset_new_from_idx_files("mnist_database/mnist_test.image", "mnist_database/mnist_test.label", NULL)))
        return -1;
    
    //create new network
    if(!(net = nlib_network_new_from_file("fcnet1_46_simple_reg.xml", true, NULL)))
        return -1;
    
    //Momentum of 0.6 and L2-constant of 0.8
    nlib_network_set_momentum(net, 0.6);
    nlib_network_set_regularization_param(net, 0.8);
    //Learning rate of 0.1, 5 epochs and a mini-batch size of 10
    nlib_network_sgd_validation(net, data_train, 0.1, 5, 10, data_test, true);
    //save network
    nlib_network_save_to_file(net, "lenet5_test", NULL);
    
    //free resources
    nlib_network_free(net);
    nlib_dataset_free(data_train);
    nlib_dataset_free(data_test);
    nlib_exit();
    return 0;
}
