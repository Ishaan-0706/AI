mod tokenizer;
use tokenizer::Tokenizer;
fn main(){
    let mut tokenizer = Tokenizer::new();
    let ids = tokenizer.encode("the cat sat");
    println!("Token IDs: {:?}", ids);
    let decode = tokenizer.decode(&ids);
    println!("Decoded: {:?}", decode);

}