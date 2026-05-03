#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "png.h"
#include <vector>
#include <assert.h>
#include <iostream>
#include <memory>
#include "utils/image.h"
#include "utils/dct.h"
#include <string>
#include <chrono>
#include <omp.h>

Image<float> get_srm_3x3() {
    //Primero es necesario transformar el código a una versión paralelizable, con un for básico.
    Image<float> kernel(3, 3, 1);

    float values[3][3] = {
        {-1,  2, -1},
        { 2, -4,  2},
        {-1,  2, -1}
    };
    // De manera predeterminada las variables del for ya son privadas y las externas (kernel y values) son shared
    // El schedule predeterminado es statico el cual esta correcto
    //#pragma omp parallel for //collapse(2) para probar paralelizando ambos for (combina los 2 for en uno)
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            kernel.set(i, j, 0, values[i][j]);
        }
    }
    return kernel;
}

Image<float> get_srm_5x5() {
    Image<float> kernel(5, 5, 1);

    float values[5][5] = {
        {-1,  2, -2,  2, -1},
        { 2, -6,  8, -6,  2},
        {-2,  8, -12, 8, -2},
        { 2, -6,  8, -6,  2},
        {-1,  2, -2,  2, -1}
    };
    //#pragma omp parallel for
    for (int i = 0; i < 5; i++) {          
        for (int j = 0; j < 5; j++) {      
            kernel.set(i, j, 0, values[i][j]);
        }
    }

    return kernel;
}

Image<float> get_srm_kernel(int size) {
    assert(size == 3 || size == 5);
    switch(size){
        case 3:
            return get_srm_3x3();
        case 5:
            return get_srm_5x5();
    }
    return get_srm_3x3();
}


Image<unsigned char> compute_srm(const Image<unsigned char> &image, int kernel_size) {
    auto begin = std::chrono::steady_clock::now();
    std::cout<<"Computing SRM "<<kernel_size<<"x"<<kernel_size<<"..."<<std::endl;          
    Image<float> srm = image.to_grayscale().convert<float>();
    srm = srm.convolution(get_srm_kernel(kernel_size));
    srm = srm.abs().normalized();
    srm = srm * 255;
    Image<unsigned char> result = srm.convert<unsigned char>();
    
    auto end = std::chrono::steady_clock::now();
    std::cout<<"SRM elapsed time: "<<std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()<<"ms"<<std::endl;
    return result;
}

Image<unsigned char> compute_dct(const Image<unsigned char> &image, int block_size, bool invert) {
    auto begin = std::chrono::steady_clock::now();
    std::cout<<"Computing"; 
    if (invert) std::cout<<" inverse";
    else std::cout<<" direct";
    std::cout<<" DCT "<<block_size<<"x"<<block_size<<"..."<<std::endl;
    Image<float> grayscale = image.convert<float>().to_grayscale();
    std::vector<Block<float>> blocks = grayscale.get_blocks(block_size);
    #pragma omp taskloop
    for(int i=0;i<blocks.size();i++){
        float **dctBlock = dct::create_matrix(block_size, block_size);
        dct::direct(dctBlock, blocks[i], 0);
        if (invert) {
          for(int k=0;k<blocks[i].size/2;k++)
            for(int l=0;l<blocks[i].size/2;l++)
              dctBlock[k][l] = 0.0;
          dct::inverse(blocks[i], dctBlock, 0, 0.0, 255.);
        }else dct::assign(dctBlock, blocks[i], 0);
        dct::delete_matrix(dctBlock);
    }
    Image<unsigned char> result = grayscale.convert<unsigned char>();
    auto end = std::chrono::steady_clock::now();
    if (invert) std::cout<<"DCT inversa elapsed time: "<<std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()<<"ms"<<std::endl;
    else{std::cout<<"DCT elapsed time: "<<std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()<<"ms"<<std::endl;}
    return result;
}

Image<unsigned char> compute_ela(const Image<unsigned char> &image, int quality){
    std::cout<<"Computing ELA..."<<std::endl;
    auto begin = std::chrono::steady_clock::now();
    Image<unsigned char> grayscale = image.to_grayscale();
    save_to_file("_temp.jpg", grayscale, quality);
    Image<float> compressed = load_from_file("_temp.jpg").convert<float>();
    compressed = compressed + (grayscale.convert<float>()*(-1));
    compressed = compressed.abs().normalized() * 255;
    Image<unsigned char> result = compressed.convert<unsigned char>();
    auto end = std::chrono::steady_clock::now();
    std::cout<<"ELA elapsed time: "<<std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()<<"ms"<<std::endl;
    return result;
}

int main(int argc, char **argv) {
    omp_set_num_threads(16); //indicar numero de hilos
    auto start = std::chrono::high_resolution_clock::now();
    if(argc == 1) {
        std::cerr<<"Image filename missing from arguments. Usage ./dct <filename>"<<std::endl;
        exit(1);
    }
    
    int block_size=8;
    Image<unsigned char> image = load_from_file(argv[1]);
    #pragma omp parallel
    {
    #pragma omp single
    {
        #pragma omp task
        compute_srm(image, 3);

        #pragma omp task
        compute_srm(image, 5);

        #pragma omp task
        compute_ela(image, 90);

        #pragma omp task
        compute_dct(image, block_size, true);

        #pragma omp task
        compute_dct(image, block_size, false);
    }
    }   
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Tiempo total del programa OPENMP: " << elapsed.count() << " segundos" << std::endl;
    return 0;
}