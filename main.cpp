#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class Matrix {
public:
    Matrix() : rows_(0), cols_(0) {}

    Matrix(std::size_t rows, std::size_t cols, double initialValue = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, initialValue) {}

    std::size_t rows() const {
        return rows_;
    }

    std::size_t cols() const {
        return cols_;
    }

    double& at(std::size_t row, std::size_t col) {
        return data_[row * cols_ + col];
    }

    double at(std::size_t row, std::size_t col) const {
        return data_[row * cols_ + col];
    }

    static Matrix multiply(const Matrix& left, const Matrix& right) {
        if (left.cols_ != right.rows_) {
            throw std::invalid_argument("Matrix dimension mismatch in multiply.");
        }
        Matrix result(left.rows_, right.cols_, 0.0);
        for (std::size_t r = 0; r < left.rows_; ++r) {
            for (std::size_t k = 0; k < left.cols_; ++k) {
                double leftValue = left.at(r, k);
                for (std::size_t c = 0; c < right.cols_; ++c) {
                    result.at(r, c) += leftValue * right.at(k, c);
                }
            }
        }
        return result;
    }

    static Matrix multiplyTransposeRight(const Matrix& left, const Matrix& right) {
        if (left.cols_ != right.cols_) {
            throw std::invalid_argument("Matrix dimension mismatch in multiplyTransposeRight.");
        }
        Matrix result(left.rows_, right.rows_, 0.0);
        for (std::size_t r = 0; r < left.rows_; ++r) {
            for (std::size_t c = 0; c < right.rows_; ++c) {
                double sum = 0.0;
                for (std::size_t k = 0; k < left.cols_; ++k) {
                    sum += left.at(r, k) * right.at(c, k);
                }
                result.at(r, c) = sum;
            }
        }
        return result;
    }

    static Matrix multiplyTransposeLeft(const Matrix& left, const Matrix& right) {
        if (left.rows_ != right.rows_) {
            throw std::invalid_argument("Matrix dimension mismatch in multiplyTransposeLeft.");
        }
        Matrix result(left.cols_, right.cols_, 0.0);
        for (std::size_t r = 0; r < left.cols_; ++r) {
            for (std::size_t k = 0; k < left.rows_; ++k) {
                double leftValue = left.at(k, r);
                for (std::size_t c = 0; c < right.cols_; ++c) {
                    result.at(r, c) += leftValue * right.at(k, c);
                }
            }
        }
        return result;
    }

    Matrix addColumnVector(const Matrix& columnVector) const {
        if (rows_ != columnVector.rows_ || columnVector.cols_ != 1) {
            throw std::invalid_argument("Matrix dimension mismatch in addColumnVector.");
        }
        Matrix result(rows_, cols_, 0.0);
        for (std::size_t r = 0; r < rows_; ++r) {
            double bias = columnVector.at(r, 0);
            for (std::size_t c = 0; c < cols_; ++c) {
                result.at(r, c) = at(r, c) + bias;
            }
        }
        return result;
    }

    Matrix sumColumns() const {
        Matrix result(rows_, 1, 0.0);
        for (std::size_t r = 0; r < rows_; ++r) {
            double sum = 0.0;
            for (std::size_t c = 0; c < cols_; ++c) {
                sum += at(r, c);
            }
            result.at(r, 0) = sum;
        }
        return result;
    }

    Matrix subtract(const Matrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("Matrix dimension mismatch in subtract.");
        }
        Matrix result(rows_, cols_, 0.0);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] - other.data_[i];
        }
        return result;
    }

    Matrix scale(double factor) const {
        Matrix result(rows_, cols_, 0.0);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] * factor;
        }
        return result;
    }

    Matrix elementwiseMultiply(const Matrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("Matrix dimension mismatch in elementwiseMultiply.");
        }
        Matrix result(rows_, cols_, 0.0);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] * other.data_[i];
        }
        return result;
    }

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<double> data_;
};

class Dataset {
public:
    Dataset() = default;

    Dataset(const Matrix& inputs, const Matrix& targets)
        : inputs_(inputs), targets_(targets) {
        if (inputs_.cols() != targets_.cols()) {
            throw std::invalid_argument("Dataset sample count mismatch between inputs and targets.");
        }
    }

    const Matrix& inputs() const {
        return inputs_;
    }

    const Matrix& targets() const {
        return targets_;
    }

    std::size_t sampleCount() const {
        return inputs_.cols();
    }

    Dataset selectBatch(const std::vector<std::size_t>& indices) const {
        Matrix batchInputs(inputs_.rows(), indices.size(), 0.0);
        Matrix batchTargets(targets_.rows(), indices.size(), 0.0);
        for (std::size_t batchCol = 0; batchCol < indices.size(); ++batchCol) {
            std::size_t sampleIndex = indices[batchCol];
            for (std::size_t r = 0; r < inputs_.rows(); ++r) {
                batchInputs.at(r, batchCol) = inputs_.at(r, sampleIndex);
            }
            for (std::size_t r = 0; r < targets_.rows(); ++r) {
                batchTargets.at(r, batchCol) = targets_.at(r, sampleIndex);
            }
        }
        return Dataset(batchInputs, batchTargets);
    }

    std::pair<Dataset, Dataset> split(double trainRatio, unsigned int seed) const {
        if (trainRatio <= 0.0 || trainRatio >= 1.0) {
            throw std::invalid_argument("Train ratio must be strictly between 0 and 1.");
        }
        std::vector<std::size_t> indices(sampleCount());
        std::iota(indices.begin(), indices.end(), 0);
        std::mt19937 generator(seed);
        std::shuffle(indices.begin(), indices.end(), generator);

        std::size_t trainCount = static_cast<std::size_t>(std::round(static_cast<double>(sampleCount()) * trainRatio));
        trainCount = std::max<std::size_t>(1, std::min(trainCount, sampleCount() - 1));

        std::vector<std::size_t> trainIndices(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(trainCount));
        std::vector<std::size_t> testIndices(indices.begin() + static_cast<std::ptrdiff_t>(trainCount), indices.end());

        return {selectBatch(trainIndices), selectBatch(testIndices)};
    }

    static Dataset createXorDataset() {
        Matrix inputs(2, 4, 0.0);
        Matrix targets(1, 4, 0.0);

        inputs.at(0, 0) = 0.0;
        inputs.at(1, 0) = 0.0;
        targets.at(0, 0) = 0.0;

        inputs.at(0, 1) = 0.0;
        inputs.at(1, 1) = 1.0;
        targets.at(0, 1) = 1.0;

        inputs.at(0, 2) = 1.0;
        inputs.at(1, 2) = 0.0;
        targets.at(0, 2) = 1.0;

        inputs.at(0, 3) = 1.0;
        inputs.at(1, 3) = 1.0;
        targets.at(0, 3) = 0.0;

        return Dataset(inputs, targets);
    }

    static Dataset createCircleDataset(std::size_t sampleCount, double radius, unsigned int seed) {
        Matrix inputs(2, sampleCount, 0.0);
        Matrix targets(1, sampleCount, 0.0);

        std::mt19937 generator(seed);
        std::uniform_real_distribution<double> coordinateDistribution(-1.5, 1.5);
        double radiusSquared = radius * radius;

        for (std::size_t i = 0; i < sampleCount; ++i) {
            double x = coordinateDistribution(generator);
            double y = coordinateDistribution(generator);
            double distanceSquared = x * x + y * y;
            inputs.at(0, i) = x;
            inputs.at(1, i) = y;
            targets.at(0, i) = (distanceSquared <= radiusSquared) ? 1.0 : 0.0;
        }

        return Dataset(inputs, targets);
    }

private:
    Matrix inputs_;
    Matrix targets_;
};

class Layer {
public:
    enum class Activation {
        Tanh,
        Sigmoid
    };

    Layer(std::size_t inputSize, std::size_t outputSize, Activation activation, std::mt19937& generator)
        : inputSize_(inputSize),
          outputSize_(outputSize),
          activation_(activation),
          weights_(outputSize, inputSize, 0.0),
          biases_(outputSize, 1, 0.0),
          weightFirstMoment_(outputSize, inputSize, 0.0),
          weightSecondMoment_(outputSize, inputSize, 0.0),
          biasFirstMoment_(outputSize, 1, 0.0),
          biasSecondMoment_(outputSize, 1, 0.0) {
        double limit = std::sqrt(6.0 / static_cast<double>(inputSize + outputSize));
        std::uniform_real_distribution<double> distribution(-limit, limit);
        for (std::size_t r = 0; r < outputSize_; ++r) {
            for (std::size_t c = 0; c < inputSize_; ++c) {
                weights_.at(r, c) = distribution(generator);
            }
        }
    }

    static double sigmoid(double value) {
        if (value >= 0.0) {
            double expValue = std::exp(-value);
            return 1.0 / (1.0 + expValue);
        }
        double expValue = std::exp(value);
        return expValue / (1.0 + expValue);
    }

    Matrix forward(const Matrix& input) {
        lastInput_ = input;
        Matrix linear = Matrix::multiply(weights_, input).addColumnVector(biases_);
        Matrix output(linear.rows(), linear.cols(), 0.0);
        for (std::size_t r = 0; r < linear.rows(); ++r) {
            for (std::size_t c = 0; c < linear.cols(); ++c) {
                double z = linear.at(r, c);
                if (activation_ == Activation::Tanh) {
                    output.at(r, c) = std::tanh(z);
                } else {
                    output.at(r, c) = sigmoid(z);
                }
            }
        }
        lastActivation_ = output;
        return output;
    }

    Matrix forwardConst(const Matrix& input) const {
        Matrix linear = Matrix::multiply(weights_, input).addColumnVector(biases_);
        Matrix output(linear.rows(), linear.cols(), 0.0);
        for (std::size_t r = 0; r < linear.rows(); ++r) {
            for (std::size_t c = 0; c < linear.cols(); ++c) {
                double z = linear.at(r, c);
                if (activation_ == Activation::Tanh) {
                    output.at(r, c) = std::tanh(z);
                } else {
                    output.at(r, c) = sigmoid(z);
                }
            }
        }
        return output;
    }

    Matrix backwardFromDelta(const Matrix& deltaZ) {
        lastWeightGradient_ = Matrix::multiplyTransposeRight(deltaZ, lastInput_);
        lastBiasGradient_ = deltaZ.sumColumns();
        return Matrix::multiplyTransposeLeft(weights_, deltaZ);
    }

    Matrix backwardFromActivationGradient(const Matrix& gradActivation) {
        Matrix deltaZ(gradActivation.rows(), gradActivation.cols(), 0.0);
        for (std::size_t r = 0; r < gradActivation.rows(); ++r) {
            for (std::size_t c = 0; c < gradActivation.cols(); ++c) {
                double a = lastActivation_.at(r, c);
                double derivative = 0.0;
                if (activation_ == Activation::Tanh) {
                    derivative = 1.0 - a * a;
                } else {
                    derivative = a * (1.0 - a);
                }
                deltaZ.at(r, c) = gradActivation.at(r, c) * derivative;
            }
        }
        return backwardFromDelta(deltaZ);
    }

    void updateAdam(
        double learningRate,
        double beta1,
        double beta2,
        double epsilon,
        std::size_t timeStep) {
        double biasCorrection1 = 1.0 - std::pow(beta1, static_cast<double>(timeStep));
        double biasCorrection2 = 1.0 - std::pow(beta2, static_cast<double>(timeStep));

        for (std::size_t r = 0; r < outputSize_; ++r) {
            for (std::size_t c = 0; c < inputSize_; ++c) {
                double grad = lastWeightGradient_.at(r, c);
                double m = beta1 * weightFirstMoment_.at(r, c) + (1.0 - beta1) * grad;
                double v = beta2 * weightSecondMoment_.at(r, c) + (1.0 - beta2) * grad * grad;
                weightFirstMoment_.at(r, c) = m;
                weightSecondMoment_.at(r, c) = v;
                double mHat = m / biasCorrection1;
                double vHat = v / biasCorrection2;
                weights_.at(r, c) -= learningRate * mHat / (std::sqrt(vHat) + epsilon);
            }

            double biasGrad = lastBiasGradient_.at(r, 0);
            double mb = beta1 * biasFirstMoment_.at(r, 0) + (1.0 - beta1) * biasGrad;
            double vb = beta2 * biasSecondMoment_.at(r, 0) + (1.0 - beta2) * biasGrad * biasGrad;
            biasFirstMoment_.at(r, 0) = mb;
            biasSecondMoment_.at(r, 0) = vb;
            double mbHat = mb / biasCorrection1;
            double vbHat = vb / biasCorrection2;
            biases_.at(r, 0) -= learningRate * mbHat / (std::sqrt(vbHat) + epsilon);
        }
    }

    void saveToStream(std::ostream& out) const {
        out << weights_.rows() << " " << weights_.cols() << std::endl;
        for (std::size_t r = 0; r < weights_.rows(); ++r) {
            for (std::size_t c = 0; c < weights_.cols(); ++c) {
                if (c > 0) {
                    out << " ";
                }
                out << weights_.at(r, c);
            }
            out << std::endl;
        }
        out << biases_.rows() << " " << biases_.cols() << std::endl;
        for (std::size_t r = 0; r < biases_.rows(); ++r) {
            out << biases_.at(r, 0) << std::endl;
        }
    }

    void loadFromStream(std::istream& in) {
        std::size_t weightRows = 0;
        std::size_t weightCols = 0;
        if (!(in >> weightRows >> weightCols) || weightRows != outputSize_ || weightCols != inputSize_) {
            throw std::runtime_error("Invalid weight dimensions in model file.");
        }
        for (std::size_t r = 0; r < weightRows; ++r) {
            for (std::size_t c = 0; c < weightCols; ++c) {
                if (!(in >> weights_.at(r, c))) {
                    throw std::runtime_error("Failed to read weight value from model file.");
                }
            }
        }
        std::size_t biasRows = 0;
        std::size_t biasCols = 0;
        if (!(in >> biasRows >> biasCols) || biasRows != outputSize_ || biasCols != 1) {
            throw std::runtime_error("Invalid bias dimensions in model file.");
        }
        for (std::size_t r = 0; r < biasRows; ++r) {
            if (!(in >> biases_.at(r, 0))) {
                throw std::runtime_error("Failed to read bias value from model file.");
            }
        }
        weightFirstMoment_ = Matrix(outputSize_, inputSize_, 0.0);
        weightSecondMoment_ = Matrix(outputSize_, inputSize_, 0.0);
        biasFirstMoment_ = Matrix(outputSize_, 1, 0.0);
        biasSecondMoment_ = Matrix(outputSize_, 1, 0.0);
    }

private:
    std::size_t inputSize_;
    std::size_t outputSize_;
    Activation activation_;
    Matrix weights_;
    Matrix biases_;
    Matrix lastInput_;
    Matrix lastActivation_;
    Matrix lastWeightGradient_;
    Matrix lastBiasGradient_;
    Matrix weightFirstMoment_;
    Matrix weightSecondMoment_;
    Matrix biasFirstMoment_;
    Matrix biasSecondMoment_;
};

class NeuralNetwork {
public:
    NeuralNetwork(const std::vector<std::size_t>& topology, unsigned int seed = 42)
        : topology_(topology), seed_(seed), adamTimeStep_(0) {
        if (topology_.size() < 2) {
            throw std::invalid_argument("Topology must contain at least input and output layers.");
        }
        std::mt19937 generator(seed_);
        for (std::size_t i = 0; i + 1 < topology_.size(); ++i) {
            if (topology_[i] == 0 || topology_[i + 1] == 0) {
                throw std::invalid_argument("Layer size must be greater than zero.");
            }
            Layer::Activation activation = (i + 2 == topology_.size())
                ? Layer::Activation::Sigmoid
                : Layer::Activation::Tanh;
            layers_.emplace_back(topology_[i], topology_[i + 1], activation, generator);
        }
    }

    Matrix predict(const Matrix& inputs) const {
        Matrix current = inputs;
        for (const Layer& layer : layers_) {
            current = layer.forwardConst(current);
        }
        return current;
    }

    double predictSingle(double x, double y) const {
        Matrix input(2, 1, 0.0);
        input.at(0, 0) = x;
        input.at(1, 0) = y;
        Matrix output = predict(input);
        return output.at(0, 0);
    }

    static double computeBinaryCrossEntropy(const Matrix& predictions, const Matrix& targets) {
        double epsilon = 1e-7;
        double totalLoss = 0.0;
        std::size_t totalElements = predictions.rows() * predictions.cols();
        for (std::size_t r = 0; r < predictions.rows(); ++r) {
            for (std::size_t c = 0; c < predictions.cols(); ++c) {
                double p = std::clamp(predictions.at(r, c), epsilon, 1.0 - epsilon);
                double y = targets.at(r, c);
                totalLoss += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
            }
        }
        return totalLoss / static_cast<double>(totalElements);
    }

    static double computeAccuracy(const Matrix& predictions, const Matrix& targets) {
        std::size_t correctCount = 0;
        std::size_t totalCount = predictions.rows() * predictions.cols();
        for (std::size_t r = 0; r < predictions.rows(); ++r) {
            for (std::size_t c = 0; c < predictions.cols(); ++c) {
                double predictedLabel = (predictions.at(r, c) >= 0.5) ? 1.0 : 0.0;
                if (std::abs(predictedLabel - targets.at(r, c)) < 0.5) {
                    ++correctCount;
                }
            }
        }
        return static_cast<double>(correctCount) / static_cast<double>(totalCount);
    }

    void train(
        const Dataset& dataset,
        std::size_t epochs,
        std::size_t batchSize,
        double learningRate,
        std::size_t logInterval,
        unsigned int shuffleSeed = 123,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double epsilon = 1e-8) {
        if (batchSize == 0) {
            throw std::invalid_argument("Batch size must be greater than zero.");
        }
        std::size_t sampleCount = dataset.sampleCount();
        std::vector<std::size_t> indices(sampleCount);
        std::iota(indices.begin(), indices.end(), 0);
        std::mt19937 shuffler(shuffleSeed);

        for (std::size_t epoch = 1; epoch <= epochs; ++epoch) {
            std::shuffle(indices.begin(), indices.end(), shuffler);

            for (std::size_t start = 0; start < sampleCount; start += batchSize) {
                std::size_t end = std::min(start + batchSize, sampleCount);
                std::vector<std::size_t> batchIndices(
                    indices.begin() + static_cast<std::ptrdiff_t>(start),
                    indices.begin() + static_cast<std::ptrdiff_t>(end));
                Dataset batch = dataset.selectBatch(batchIndices);

                Matrix activation = batch.inputs();
                for (Layer& layer : layers_) {
                    activation = layer.forward(activation);
                }

                double invBatchSize = 1.0 / static_cast<double>(batch.sampleCount());
                Matrix outputDelta = activation.subtract(batch.targets()).scale(invBatchSize);

                Matrix grad = layers_.back().backwardFromDelta(outputDelta);
                for (std::size_t i = layers_.size() - 1; i > 0; --i) {
                    grad = layers_[i - 1].backwardFromActivationGradient(grad);
                }

                ++adamTimeStep_;
                for (Layer& layer : layers_) {
                    layer.updateAdam(learningRate, beta1, beta2, epsilon, adamTimeStep_);
                }
            }

            if (epoch == 1 || epoch % logInterval == 0 || epoch == epochs) {
                Matrix predictions = predict(dataset.inputs());
                double loss = computeBinaryCrossEntropy(predictions, dataset.targets());
                double accuracy = computeAccuracy(predictions, dataset.targets()) * 100.0;
                std::cout << "Epoch " << std::setw(4) << epoch
                          << " | Loss: " << std::fixed << std::setprecision(5) << loss
                          << " | Akurasi: " << std::setprecision(2) << accuracy << "%"
                          << std::endl;
            }
        }
    }

    void saveToFile(const std::string& filePath) const {
        std::ofstream file(filePath);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file for saving: " + filePath);
        }
        file << std::setprecision(15);
        file << topology_.size() << std::endl;
        for (std::size_t i = 0; i < topology_.size(); ++i) {
            if (i > 0) {
                file << " ";
            }
            file << topology_[i];
        }
        file << std::endl;
        for (const Layer& layer : layers_) {
            layer.saveToStream(file);
        }
    }

    static NeuralNetwork loadFromFile(const std::string& filePath) {
        std::ifstream file(filePath);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file for loading: " + filePath);
        }
        std::size_t layerNodeCount = 0;
        if (!(file >> layerNodeCount) || layerNodeCount < 2) {
            throw std::runtime_error("Invalid topology header in model file.");
        }
        std::vector<std::size_t> topology(layerNodeCount);
        for (std::size_t i = 0; i < layerNodeCount; ++i) {
            if (!(file >> topology[i]) || topology[i] == 0) {
                throw std::runtime_error("Invalid layer size in model file.");
            }
        }
        NeuralNetwork network(topology, 42);
        for (Layer& layer : network.layers_) {
            layer.loadFromStream(file);
        }
        return network;
    }

private:
    std::vector<std::size_t> topology_;
    unsigned int seed_;
    std::size_t adamTimeStep_;
    std::vector<Layer> layers_;
};

void printPredictions(const NeuralNetwork& network, const Dataset& dataset, std::size_t maxSamples) {
    Matrix predictions = network.predict(dataset.inputs());
    std::size_t count = std::min(maxSamples, dataset.sampleCount());
    std::cout << std::fixed << std::setprecision(4);
    for (std::size_t i = 0; i < count; ++i) {
        double x = dataset.inputs().at(0, i);
        double y = dataset.inputs().at(1, i);
        double target = dataset.targets().at(0, i);
        double probability = predictions.at(0, i);
        int predictedClass = (probability >= 0.5) ? 1 : 0;
        std::cout << "  (" << std::setw(7) << x << ", " << std::setw(7) << y << ")"
                  << " | Target: " << static_cast<int>(target)
                  << " | Prob: " << probability
                  << " | Prediksi: " << predictedClass
                  << std::endl;
    }
}

void runXorDemo() {
    std::cout << "=== DEMO 1: XOR ===" << std::endl;
    Dataset xorDataset = Dataset::createXorDataset();
    NeuralNetwork network({2, 8, 8, 1}, 42);
    network.train(xorDataset, 600, 4, 0.02, 150, 7);

    std::cout << "Hasil prediksi XOR:" << std::endl;
    printPredictions(network, xorDataset, 4);

    Matrix finalPredictions = network.predict(xorDataset.inputs());
    double finalAccuracy = NeuralNetwork::computeAccuracy(finalPredictions, xorDataset.targets()) * 100.0;
    std::cout << "Akurasi akhir XOR: " << std::fixed << std::setprecision(2) << finalAccuracy << "%" << std::endl;
    std::cout << std::endl;
}

NeuralNetwork runCircleDemo(const std::string& modelPath) {
    std::cout << "=== DEMO 2: KLASIFIKASI LINGKARAN (radius = 1.0) ===" << std::endl;
    Dataset fullDataset = Dataset::createCircleDataset(500, 1.0, 2026);
    std::pair<Dataset, Dataset> splitData = fullDataset.split(0.8, 99);
    const Dataset& trainDataset = splitData.first;
    const Dataset& testDataset = splitData.second;

    std::cout << "Jumlah data latih: " << trainDataset.sampleCount()
              << " | Jumlah data uji: " << testDataset.sampleCount() << std::endl;

    NeuralNetwork network({2, 12, 12, 1}, 42);
    network.train(trainDataset, 120, 32, 0.015, 20, 123);

    Matrix testPredictions = network.predict(testDataset.inputs());
    double testLoss = NeuralNetwork::computeBinaryCrossEntropy(testPredictions, testDataset.targets());
    double testAccuracy = NeuralNetwork::computeAccuracy(testPredictions, testDataset.targets()) * 100.0;

    std::cout << "Contoh prediksi pada data uji:" << std::endl;
    printPredictions(network, testDataset, 8);
    std::cout << "Loss data uji: " << std::fixed << std::setprecision(5) << testLoss
              << " | Akurasi akhir data uji: " << std::setprecision(2) << testAccuracy << "%"
              << std::endl;

    network.saveToFile(modelPath);
    std::cout << "Model disimpan ke: " << modelPath << std::endl;

    NeuralNetwork loadedNetwork = NeuralNetwork::loadFromFile(modelPath);
    Matrix loadedPredictions = loadedNetwork.predict(testDataset.inputs());
    double loadedAccuracy = NeuralNetwork::computeAccuracy(loadedPredictions, testDataset.targets()) * 100.0;
    std::cout << "Akurasi model setelah dimuat ulang: " << std::fixed << std::setprecision(2)
              << loadedAccuracy << "%" << std::endl;
    std::cout << std::endl;

    return loadedNetwork;
}

void runInteractiveMode(const NeuralNetwork& network) {
    std::cout << "=== MODE INTERAKTIF (Klasifikasi Lingkaran) ===" << std::endl;
    std::cout << "Masukkan dua angka x y (dipisah spasi). Ketik 'exit' untuk keluar." << std::endl;

    std::string line;
    while (true) {
        std::cout << "Input (x y): " << std::flush;
        if (!std::getline(std::cin, line)) {
            std::cout << std::endl;
            break;
        }
        if (line == "exit" || line == "quit" || line == "q") {
            break;
        }
        std::istringstream parser(line);
        double x = 0.0;
        double y = 0.0;
        char extra = ' ';
        if (!(parser >> x >> y) || (parser >> extra) || !std::isfinite(x) || !std::isfinite(y)) {
            std::cout << "Input tidak valid. Harap masukkan tepat dua angka real, contoh: 0.5 -0.3" << std::endl;
            continue;
        }
        double probability = network.predictSingle(x, y);
        std::string label = (probability >= 0.5) ? "DI DALAM lingkaran (1)" : "DI LUAR lingkaran (0)";
        std::cout << "Probabilitas: " << std::fixed << std::setprecision(4) << probability
                  << " | Prediksi: " << label << std::endl;
    }
}

int main() {
    try {
        runXorDemo();
        const std::string modelPath = "circle_model.txt";
        NeuralNetwork circleNetwork = runCircleDemo(modelPath);
        runInteractiveMode(circleNetwork);
    } catch (const std::exception& error) {
        std::cerr << "Terjadi kesalahan: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
