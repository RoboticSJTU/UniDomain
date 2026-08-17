(define (problem problem_name)
       (:domain domain_name)
       (:objects
			vegetable1 bowl1 pot1 robot1 lid1 table1 lotus_root1
       )
       (:init
			(clear bowl1)
			(in_pot lotus_root1 pot1)
			(hand_free robot1)
			(clear lid1)
			(bowl bowl1)
			(on_table pot1 table1)
			(table table1)
			(lid lid1)
			(on_table bowl1 table1)
			(in_pot vegetable1 pot1)
			(pot pot1)
			(on lid1 pot1)
       )
       (:goal
            (and (in_bowl lotus_root1 bowl1) (on_table vegetable1 table1))
       )
)
