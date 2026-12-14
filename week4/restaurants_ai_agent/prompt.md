I want to build a restaurant order management ai agent system using langgraph.

I will explain you very clearly what i want and what will be the architecture. I will also explain you the nodes the state and the edges. In the end I will provide you test cases to run and then you tell me whether they will pass or not.

My rough plan is:
firstly there will be the menu displayed to the user. for now you generate a menu with 5 items with there name, price, and available quantity.

user will give an input to the llm, the input should include a dish name and required quantity. for now they can order only one item and whatever quantity they want. the llm have to extract the food name and the mentioned quantity. if the quantity is not mentioned then take the quantity as one. if the user input unrelated to the food ordering, then the llm should not process the request and tell the user that they can only order food, nothing else can be handled here.

once the food and the quantity extracted then the next node order_confirm will be called. the task of this node is to look at the menu and check for if the ordered items are available or not, if available is the quantity is available or not. there can be 3 cases - 
1. fully available, if the dish and ordered quantity is less than available qty or equals to available. 
2. partially available, if the dish is available but the available quantity is less than ordered qty.
3. not available, if the dish is not available in the menu or the available qty is 0.

once the llm recived the status is confirmed (fully available) it should call another node called cook_order directly. if the status is partially available it should again the user whether the user wants to place new order or continue with the available order, then call the cood_order with the food. also they can cancel the order, which will call end node directly.

this order retries will be limited to 3 attempts, means if after retires 3 times the user does not satisfied it will directly call the end node.

now when the cook_order node is called after order confiremed, there will be 2 cases. either the cooking successfull or the cooking failed. (for now we can use a probabilty function, where it will return the chance as 60% success or 40% failed).

for the cooking there can be 2 attempts overall. if the cook failed then it will again try for 2 more time. if succeed within this limit then it will call next node serve_order, otherwise it will apology to the user and go to the end node.

after succeed the status will be ready, and go to the serve_order. in this node there will be similar 2 cases, successfully served and serve failed. if failed it will to back to the cook_order node and try to cook, but if cook attempts reached its maximum attempts then it will go to end to node. if not reached then it will cook again and try to serve again. 

if successfully served then goes to the next node generate_bill. this node will generate bill with the ordered item, qty and prices and total price. then goes to the end node. 
if order failed, not delivered, generate_bill will not run. only when the order successfully served the bill will be generated.

now the state of the langgraph: 

there should be a annoted message of llm and user

there should be order details -
item name as str
required quantity as int
available quantity as int (order_confirm will write the available quantity by reading the menu)
(the llm should get to know the order confirm status by reading the state)

then there should be status 
each node will update the status as specified in the above rules
then order retry attempts which is 3
cook retry attempts 2
serve retry attepts 2

each time a filure happend and a node is retring it should decrement the conter
if any retry conter becomes 0 it means it is over. llm should understand whether it has to give a retry or issue apology by reading this counter.
in the end there should be final result whether the the order completed or not

add fuzzy matching while extracting the food name from the user input.

configuration - 
llm used - groq api key
model - openai/gpt-oss-120b
every need is in the .env file

test cases:
tc1: a user ask for a dish which is not available in the menu, then reattenpts for 3 times. if every time he ordered somthing not in the menu or irrelavent query, give apology and end.
TC2 a user aska unrealted question then he palces a order which is partial then he rejects the partial and wants to order again again he ordes a dish which is not avilable expected. END due to order retry

TC3 user places a order which can be availeble cook makes it fails once cooks again cucess serve fails once cook retries success serve does success overall success

TC4 user orders partal doesn not want partial orders again fuylly available cooks kakes it fails makes again success serve fails cook retries success serve fails again cook does not retry ue to cook retru exhaist overall FAIl

write the code ask if there are any open questions from your side.
