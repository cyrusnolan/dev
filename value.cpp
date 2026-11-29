#include "value.hpp"
#include <utility>
#include <ranges>


Value::Value(double data) : node_{std::make_shared<Node>(data)} {}
Value::Value(std::shared_ptr<Node> node) : node_{std::move(node)} {}


double Value::data() const {
  return node_->data;
}


double Value::grad() const {
  return node_->grad;
}


void Value::backward() {
  node_->grad = 1.0;
  std::vector<Node*> sorted;
  std::unordered_set<Node*> visited;
  visit(sorted, visited, node_.get());
  for (auto node : std::views::reverse(sorted)) {
    if (node->backward) {
      node->backward();
    }
  }
}


void Value::visit(std::vector<Node*>& sorted, std::unordered_set<Node*>& visited, Node* node) {
  if (visited.contains(node)) {
    return;
  }
  visited.insert(node);
  for (auto parent : node->parents) {
    visit(sorted, visited, parent.get());
  }
  sorted.push_back(node);
}


Value operator+(const Value& x, const Value& y) {
  auto out = std::make_shared<Value::Node>();
  out->data = x.node_->data + y.node_->data;
  out->parents = {x.node_, y.node_};
  out->backward = [xn = x.node_, yn = y.node_, o = out.get()] {
    xn->grad += o->grad;
    yn->grad += o->grad;
  };
  return Value(std::move(out));
}


Value operator*(const Value& x, const Value& y) {
  auto out = std::make_shared<Value::Node>();
  out->data = x.node_->data * y.node_->data;
  out->parents = {x.node_, y.node_};
  out->backward = [xn = x.node_, yn = y.node_, o = out.get()] {
    xn->grad += o->grad * yn->data;
    yn->grad += o->grad * xn->data;
  };
  return Value(std::move(out));
}

