(define (problem problem_name)
       (:domain domain_name)
       (:objects
			vegetable1 bowl1 pot1 robot1 lid1 egg1 table1
       )
       (:init
			(clear bowl1)
			(hand_free robot1)
			(clear lid1)
			(bowl bowl1)
			(on_table pot1 table1)
			(table table1)
			(lid lid1)
			(on_table bowl1 table1)
			(in_pot vegetable1 pot1)
			(pot pot1)
			(clear pot1)
			(in_pot egg1 pot1)
			(on lid1 pot1)
       )
       (:goal
            (and (in_bowl egg1 bowl1) (on_table vegetable1 table1))
       )
)
