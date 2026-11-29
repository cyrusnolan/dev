#pragma once
#include <memory>
#include <vector>
#include <functional>
#include <unordered_set>


class Value {
public:
  Value(double data);
  double data() const;
  double grad() const;
  void backward();

  friend Value operator+(const Value& x, const Value& y);
  friend Value operator*(const Value& x, const Value& y);
  friend Value operator-(const Value& x);
  friend Value pow(const Value& x, double n);
  friend Value exp(const Value& x);
  friend Value log(const Value& x);
  friend Value tanh(const Value& x);
  friend Value relu(const Value& x);

private:
  struct Node {
    double data = 0;
    double grad = 0;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward;
  };
  explicit Value(std::shared_ptr<Node> node);
  static void visit(std::vector<Node*>& sorted, std::unordered_set<Node*>& visited, Node* node);
  std::shared_ptr<Node> node_;
};


Value operator-(const Value& x, const Value& y);
Value operator/(const Value& x, const Value& y);

